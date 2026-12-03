"""Replay a rosbag2 through a consumer node and evaluate what it publishes (Humble container; needs ROS).

Starts the consumer (with use_sim_time when it is a `ros2 run` command), records `--record-topics` into
`<out>/bag`, plays every other non-/clock topic of `--bag` with `--clock`, waits for the end of play plus a drain,
stops everything and runs `--eval` on the output bag (result in `<out>/eval.json`). Every child runs in its own
process group and is killed on any exit path.

Replay is open-loop: nothing paces the player to the consumer. A consumer that stalls drops inputs at --rate 1.0
(for mpc_node use <= 0.2), so `--eval commands` results at rate 1.0 are not trustworthy.

`--eval latency`: only the compute_ms columns (wall time inside the node) mean anything on a replay. rate_hz,
the stage gaps and end-to-end use sim-time receive stamps quantised to the /clock period, so they are meaningless
at any rate. The X0 latency table must come from a live bag.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

STORAGE = os.environ.get("CAPTURE_STORAGE", "mcap")  # same default as infra/runpod/x0/capture.sh
CMD_TOPIC = "/carla/ego/command"


def start(cmd: list[str], procs: list) -> subprocess.Popen:
    procs.append(subprocess.Popen(cmd, start_new_session=True))
    return procs[-1]


def stop(p: subprocess.Popen, grace: float = 10.0) -> None:
    """SIGINT the process group (lets a recorder finish its bag), then SIGKILL whatever is left of it."""
    try:
        os.killpg(p.pid, signal.SIGINT)
        p.wait(grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(p.pid, signal.SIGKILL)  # the group outlives its leader when the leader forked children
    except ProcessLookupError:
        pass
    p.wait()


def bag_topics(bag: Path) -> list[str]:
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    return [t["topic_metadata"]["name"] for t in meta["topics_with_message_count"]]


def read_commands(bag: Path) -> dict[tuple[int, int], tuple[float, float, float]]:
    from eval_bag import read_bag  # same directory

    return {
        (m.header.stamp.sec, m.header.stamp.nanosec): (m.steer, m.throttle, m.brake)
        for _, _, m in read_bag(str(bag), {CMD_TOPIC})
    }


def compare_commands(recorded: Path, replayed: Path) -> dict:
    a, b = read_commands(recorded), read_commands(replayed)
    common = sorted(a.keys() & b.keys())
    diff = [max(abs(x - y) for x, y in zip(a[k], b[k])) for k in common]
    return {
        "n_recorded": len(a),
        "n_replayed": len(b),
        "n_common": len(common),
        "max_abs_diff": max(diff, default=None),
    }


def evaluate(kind: str, in_bag: Path, out: Path, chain: str) -> dict:
    bag, res = out / "bag", out / "eval.json"
    if kind == "commands":
        r = compare_commands(in_bag, bag)
        res.write_text(json.dumps(r, indent=2))
        return r
    here = Path(__file__).resolve().parent
    script, args = ("latency_report.py", ["--chain", chain]) if kind == "latency" else ("eval_bag.py", [kind])
    tail = ["--bag", str(bag), "--out", str(res)]
    subprocess.run([sys.executable, str(here / script), *args, *tail], check=True)
    return json.loads(res.read_text())


def run(a, procs: list) -> dict:
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = [t for t in bag_topics(a.bag) if t not in a.record_topics and t != "/clock"]
    consumer = shlex.split(a.consumers)
    if consumer[:2] == ["ros2", "run"]:
        consumer += ["--ros-args", "-p", "use_sim_time:=true"]
    c = start(consumer, procs)
    start(
        ["ros2", "bag", "record", "-s", STORAGE, "--use-sim-time", "-o", str(out / "bag"), *a.record_topics],
        procs,
    )
    t_end = time.monotonic() + a.startup  # wait for discovery; a dead child fails fast
    while time.monotonic() < t_end:
        if any(p.poll() is not None for p in procs):
            raise RuntimeError(f"child exited during startup: {[p.poll() for p in procs]}")
        time.sleep(0.2)
    play = start(
        ["ros2", "bag", "play", "--clock", "--rate", str(a.rate), "--topics", *inputs, "--", str(a.bag)],
        procs,
    )
    deadline = time.monotonic() + a.timeout
    while play.poll() is None:
        if c.poll() is not None:
            raise RuntimeError(f"consumer exited during play with {c.returncode}")
        if time.monotonic() > deadline:
            raise RuntimeError("play timed out")
        time.sleep(0.2)
    if play.returncode:
        raise RuntimeError(f"ros2 bag play failed with {play.returncode}")
    time.sleep(a.drain)
    for p in reversed(procs):
        stop(p)
    procs.clear()
    return evaluate(a.eval, a.bag, out, a.chain) if a.eval else {}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--consumers", required=True, help="command that starts the consumer node(s)")
    ap.add_argument("--record-topics", required=True, type=lambda s: s.split(","))
    ap.add_argument("--out", type=Path, required=True, help="new directory: <out>/bag and <out>/eval.json")
    ap.add_argument(
        "--rate",
        type=float,
        default=1.0,
        help="open-loop playback rate; a stalling consumer drops inputs at 1.0 (mpc_node: use <= 0.2) "
        "and --eval commands is then not trustworthy",
    )
    ap.add_argument("--eval", choices=["latency", "tracks", "ate", "commands"])
    ap.add_argument("--chain", default="mpc_node", help="latency evaluator: node chain, source first")
    ap.add_argument("--startup", type=float, default=5.0, help="s for consumer and recorder discovery")
    ap.add_argument("--drain", type=float, default=2.0, help="s after the end of play")
    ap.add_argument("--timeout", type=float, default=600.0, help="s allowed for play")
    a = ap.parse_args(argv)
    procs: list[subprocess.Popen] = []
    try:
        return run(a, procs)
    finally:
        for p in procs:  # only non-empty on a failure path
            stop(p, grace=2.0)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as e:
        sys.exit(f"replay_bag: {e}")
