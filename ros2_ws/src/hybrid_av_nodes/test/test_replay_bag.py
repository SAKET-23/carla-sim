"""scripts/replay_bag.py in the Humble container: record a LiteSim bag, replay it through mpc_node alone."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("rclpy")  # host without ROS: skip the module

pytestmark = pytest.mark.ros
REPO = Path(__file__).resolve().parents[4]
REPLAY = [sys.executable, str(REPO / "scripts/replay_bag.py")]
TICKS = 60
RECORDED = [
    *("/carla/ego/ground_truth/odom", "/carla/ground_truth/objects", "/carla/ego/traffic_context"),
    *("/carla/ego/route", "/autonomy/policy_action", "/carla/ego/command", "/safety/health", "/clock"),
]
OUTPUTS = "/carla/ego/command,/safety/health"
MPC = "ros2 run hybrid_av_nodes mpc_node --ros-args -p mode:=ground_truth"
# Replayed mpc_node compute spikes (p99 170-420 ms, live 15 ms): a depth-1 policy_action overwrite makes the action
# wait time out after 1 s, the blocked input callbacks let the depth-10 input queues overflow, whole sets drop.
# Live LiteSim/CARLA are lock-step, so this is a replay artefact. 0.2 dropped sets on a loaded host (load 10), 0.1 on
# the 2-vCPU GitHub runner; 0.05 is the CI setting.
RATE = "0.05"
# -f on the full command line: comm is cut to 15 chars, so -x never matches localization_node or static_tf
LEFTOVERS = "ros2 (run|bag|launch)|lib/hybrid_av_nodes/|lib/hybrid_av_bringup/"


def _kill(p):
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
            p.wait(10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


@pytest.fixture(scope="module")
def bag(tmp_path_factory):
    out = tmp_path_factory.mktemp("rec") / "bag"
    procs = []
    try:
        rec = subprocess.Popen(
            ["ros2", "bag", "record", "-s", "mcap", "-o", str(out), *RECORDED], start_new_session=True
        )
        procs.append(rec)
        time.sleep(3)
        stack = subprocess.Popen(
            ["ros2", "launch", "hybrid_av_bringup", "stack.launch.py", "sim:=litesim", "policy:=constant",
             "foxglove:=false", f"max_ticks:={TICKS}"],
            start_new_session=True,
        )  # fmt: skip
        procs.append(stack)
        stack.wait(timeout=180)
        time.sleep(2)  # recorder drain
    finally:
        for p in reversed(procs):
            _kill(p)
    return out


def _replay(bag, tmp_path, kind, consumers=MPC):
    out = tmp_path / "out"
    r = subprocess.run(
        [*REPLAY, "--bag", str(bag), "--consumers", consumers, "--record-topics", OUTPUTS,
         "--out", str(out), "--eval", kind, "--rate", RATE],
        check=False, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    return r, out


def test_replay_reproduces_commands(bag, tmp_path):
    r, out = _replay(bag, tmp_path, "commands")
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "eval.json").read_text())
    assert res["n_recorded"] == res["n_replayed"] == res["n_common"] >= TICKS - 2, res
    assert res["max_abs_diff"] < 1e-6, res


def test_replay_latency_eval_runs(bag, tmp_path):
    r, out = _replay(bag, tmp_path, "latency")
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "eval.json").read_text())
    assert res["nodes"]["mpc_node"]["n"] >= 25, res


def test_replay_kills_children_on_failure(bag, tmp_path):
    # the consumer leaves a node behind in its own process group, then exits non-zero
    consumer = "bash -c 'ros2 run hybrid_av_nodes policy_node & sleep 2; exit 3'"
    r, _ = _replay(bag, tmp_path, "commands", consumer)
    assert r.returncode != 0
    left = subprocess.run(["pgrep", "-f", LEFTOVERS], check=False, capture_output=True, text=True)
    assert left.stdout == "", left.stdout
