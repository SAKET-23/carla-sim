"""X3 launch switches (filter, mapping), Foxglove layout and replay_mapping CLI. Layout and CLI run on the host."""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
STACK = REPO / "ros2_ws/src/hybrid_av_bringup/launch/stack.launch.py"
LAYOUT = REPO / "ros2_ws/src/hybrid_av_bringup/foxglove/x3_layout.json"
# 02-architecture.md section 5 topics a layout may show, plus the three X3 additions
TOPICS = {
    "/carla/ego/camera/front/image", "/viz/camera_throttled", "/carla/ego/lidar/points",
    "/perception/tracks3d", "/perception/tracks3d/markers", "/perception/predictions",
    "/perception/predictions/markers", "/map/costmap", "/map/dynamic", "/map/static", "/map/voxels",
    "/map/fleet", "/localization/ego_state",
}  # fmt: skip


def _executables(**args):
    pytest.importorskip("launch")
    spec = importlib.util.spec_from_file_location("stack_launch", STACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = type("Ctx", (), {"launch_configurations": {**mod.ARGS, "foxglove": "false", **args}})()
    return mod, {n.node_executable for n in mod._nodes(ctx) if hasattr(n, "node_executable")}


def test_launch_defaults_reproduce_legacy():
    mod, ex = _executables()
    assert mod.ARGS["filter"] == "cv" and mod.ARGS["mapping"] == "off"
    assert not {"mapping_node", "prediction_node", "fleet_map_node"} & ex
    _, ex = _executables(mode="perception", sim="carla")
    assert not {"mapping_node", "prediction_node"} & ex


def test_launch_imm_starts_prediction_node():
    assert "prediction_node" in _executables(filter="imm")[1]


def test_launch_mapping_local_starts_mapping_node():
    ex = _executables(mapping="local")[1]
    assert "mapping_node" in ex and "fleet_map_node" not in ex
    ex = _executables(mapping="local+fleet", fleet="1")[1]
    assert {"mapping_node", "fleet_map_node"} <= ex


def test_launch_rejects_unknown_filter_and_mapping():
    for bad in ({"filter": "kf"}, {"mapping": "global"}):
        with pytest.raises(RuntimeError):
            _executables(**bad)


def test_foxglove_layout_topics_exist():
    layout = json.loads(LAYOUT.read_text())
    used = set(re.findall(r'"(/[A-Za-z0-9_/]+)', json.dumps(layout)))
    assert used and used <= TOPICS, used - TOPICS
    assert {"/perception/tracks3d/markers", "/perception/predictions/markers", "/map/voxels", "/map/costmap",
            "/map/dynamic"} <= used  # fmt: skip


def test_replay_script_cli_help():
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts/replay_mapping.py"), "--help"], check=False, capture_output=True
    )
    assert r.returncode == 0
