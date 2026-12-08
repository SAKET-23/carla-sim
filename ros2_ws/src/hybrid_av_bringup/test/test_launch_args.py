"""stack.launch.py arguments and the LiteSim closed loop through it (ROS dev container only)."""

import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.ros
LAUNCH = ["ros2", "launch", "hybrid_av_bringup", "stack.launch.py"]
STACK = Path(__file__).parents[1] / "launch/stack.launch.py"
NODES = {"litesim_node", "mpc_node", "policy_node", "localization_node", "static_tf"}


def test_litesim_rejects_perception_mode():
    r = subprocess.run(
        [*LAUNCH, "sim:=litesim", "mode:=perception", "foxglove:=false"],
        check=False, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert r.returncode != 0
    assert "perception mode needs sim:=carla" in r.stdout + r.stderr


def test_litesim_ground_truth_runs_and_exits(tmp_path):
    import rclpy
    import tf2_ros
    from rclpy.time import Time

    proc = subprocess.Popen(
        [*LAUNCH, "sim:=litesim", "mode:=ground_truth", "policy:=constant", "foxglove:=false", "max_ticks:=40",
         f"result_path:={tmp_path / 'result.json'}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    rclpy.init()
    n = rclpy.create_node("launch_probe")
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf, n, spin_thread=False)
    names, found = set(), False
    end = time.monotonic() + 120
    while time.monotonic() < end and proc.poll() is None and not (found and NODES <= names):
        rclpy.spin_once(n, timeout_sec=0.1)
        names |= {nm for nm, _ in n.get_node_names_and_namespaces()}
        found = found or buf.can_transform("base_link", "lidar_top", Time())
    try:
        code = proc.wait(timeout=120)  # ends by itself after 40 ticks
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("launch did not exit after max_ticks")
    out = proc.stdout.read()
    n.destroy_node()
    rclpy.shutdown()
    assert NODES <= names, names
    assert found, "no TF base_link -> lidar_top"
    assert code == 0, out[-2000:]
    stats = json.loads((tmp_path / "result.json").read_text())["tick_stats"]
    assert stats["ticks"] == 40 and stats["warmup_ticks"] == 0 and stats["late_commands"] == 0, (
        stats,
        out[-2000:],
    )


def test_rig_arg_names_and_path(tmp_path):
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = Path(mod._repo_path("configs/sensors"))
    assert mod.ARGS["rig"] == "" and mod.ARGS["rig_groups"] == ""
    assert mod._rig_path("") == mod._rig_path("v1") == str(cfg / "carla_rig.yaml")
    assert mod._rig_path("v2") == str(cfg / "carla_rig_v2.yaml")
    assert mod._rig_path("slam_capture") == str(cfg / "slam_capture.yaml")
    assert mod._rig_path(str(tmp_path / "mine.yaml")) == str(tmp_path / "mine.yaml")


def _launch_executables(**args):
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = type("Ctx", (), {"launch_configurations": {**mod.ARGS, "foxglove": "false", **args}})()
    return {n.node_executable for n in mod._nodes(ctx) if hasattr(n, "node_executable")}


def test_launch_fleet_arg_default_zero():
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ARGS["fleet"] == "0" and mod.ARGS["mapping"] == "off"
    assert "fleet_map_node" not in _launch_executables()
    assert "fleet_map_node" in _launch_executables(mapping="local+fleet", fleet="2")


def test_launch_args_controller_and_safety_defaults():
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ARGS["controller"] == "ltv" and mod.ARGS["safety"] == "off"
    assert "watchdog_node" not in _launch_executables()
    assert "watchdog_node" in _launch_executables(safety="on")
    assert "watchdog_node" in _launch_executables(supervisor="l3")  # on is implied


def _watch(**args):
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = type("Ctx", (), {"launch_configurations": {**mod.ARGS, "foxglove": "false", **args}})()
    nodes = mod._nodes(ctx)
    (wd,) = [n for n in nodes if getattr(n, "node_executable", "") == "watchdog_node"]

    def text(x):  # launch_ros normalises parameter keys/values to tuples of TextSubstitution
        return "".join(i.text for i in x) if isinstance(x, tuple) else x

    (watched,) = [text(v) for p in wd._Node__parameters for k, v in p.items() if text(k) == "watch"]
    launched = {n.node_executable for n in nodes if hasattr(n, "node_executable")}
    watched = yaml.safe_load(watched)  # launch_ros yaml-dumps str parameter values; the node loads them back
    return set(watched.split(",")), launched


def test_watchdog_watches_only_launched_nodes():
    watch, launched = _watch(sim="litesim", mode="ground_truth", safety="on")
    assert watch == {"localization_node", "mpc_node"} and watch <= launched
    assert not {"detection_node", "tracker_node", "planner_node", "fusion_localization_node"} & watch
    watch, launched = _watch(mode="perception", sim="carla", safety="on")
    assert watch == {"localization_node", "mpc_node", "detection_node", "tracker_node"} <= launched
    assert _watch(sim="litesim", safety="on", planner="frenet", localization="fused")[0] == {
        "fusion_localization_node", "mpc_node", "planner_node",
    }  # fmt: skip


def test_launch_planner_args_default_route_and_frenet_starts_planner_node():
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ARGS["planner"] == "route" and mod.ARGS["goal"] == "route"
    assert "planner_node" not in _launch_executables()
    assert "planner_node" in _launch_executables(planner="frenet", goal="10,2", lane_graph="g.json")
    with pytest.raises(RuntimeError):
        _launch_executables(planner="lattice")


def test_every_watched_node_has_a_watchdog_row_fused_matches_localization():
    from hybrid_av.safety.watchdog import load_specs

    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = {s.node: s for s in load_specs(Path(STACK).parents[4] / "configs/safety/watchdog.yaml")}
    assert _watch(mode="perception", sim="carla", safety="on", planner="frenet", localization="fused")[
        0
    ] <= set(rows)
    fused, loc = rows["fusion_localization_node"], rows["localization_node"]
    assert (fused.topic, fused.period_ticks, fused.deadline_ms, fused.critical) == (
        loc.topic, loc.period_ticks, loc.deadline_ms, loc.critical,
    )  # fmt: skip
