"""Bridge publish benchmark and bridge NodeHealth on fake data (ROS dev container)."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

rclpy = pytest.importorskip("rclpy")

from hybrid_av_nodes.carla_bridge import CarlaBridge
from hybrid_av_nodes.fake_sensors import FakeRigData

from hybrid_av.sim.carla_backend.sensors import load_rig
from hybrid_av.types import EgoState, Observation, TrafficContext, TrafficLightState

pytestmark = pytest.mark.ros
ROOT = Path(__file__).resolve().parents[4]
RIG = str(ROOT / "configs" / "sensors" / "carla_rig.yaml")


def test_bridge_health_reported():
    rclpy.init(args=["--ros-args", "-p", f"sensors:={RIG}"])
    node = CarlaBridge()
    try:
        ctx = TrafficContext(
            TrafficLightState.NONE, float("inf"), float("inf"), float("inf"), 14.0, 3.5, 0.0, 0.0
        )
        obs = Observation(EgoState(0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0), (), ctx, 1.0, "ground_truth")
        fake, reports = FakeRigData(RIG, n_lidar_points=2000), []
        node.health._emit = lambda stamp, name, period, compute, misses: reports.append((name, compute))
        node.driver = NS(sim=NS(last_sensor_data=fake.frame(0, 0.0), last_frame=0), obs=obs)
        node.publish(0.0)
        assert [n for n, _ in reports] == ["carla_bridge"] and reports[0][1] > 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_bench_runs_small(tmp_path):
    out = tmp_path / "b.json"
    cmd = [sys.executable, str(ROOT / "scripts" / "bridge_publish_bench.py"), "--rig", RIG, "--ticks", "5",
           "--size", "160x90", "--lidar-points", "2000", "--out", str(out)]  # fmt: skip
    subprocess.run(cmd, check=True, timeout=120)
    res = json.loads(out.read_text())
    assert res["total_p50_ms"] > 0
    assert set(res["per_sensor"]) == {s.id for s in load_rig(RIG)}
