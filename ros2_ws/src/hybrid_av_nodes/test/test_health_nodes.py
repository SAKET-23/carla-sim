"""launch_testing: the LiteSim stack's nodes publish NodeHealth on /safety/health (ROS dev container only)."""

import time
import unittest

import launch
import launch.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from hybrid_av_msgs.msg import NodeHealth
from rclpy.qos import QoSProfile, ReliabilityPolicy

pytestmark = pytest.mark.ros
EXPECTED = {"litesim_node", "policy_node", "mpc_node", "localization_node"}


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    # the stack waits for our subscription before ticking (strict peers), so the test node is up first
    stack = launch.actions.ExecuteProcess(
        cmd=["ros2", "launch", "hybrid_av_bringup", "stack.launch.py", "sim:=litesim", "mode:=ground_truth",
             "policy:=constant", "foxglove:=false", "max_ticks:=60"],
        output="screen",
    )  # fmt: skip
    return launch.LaunchDescription([stack, launch_testing.actions.ReadyToTest()])


class TestHealthNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_health_reports(self):
        n = rclpy.create_node("health_probe")
        reports = []
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
        n.create_subscription(NodeHealth, "/safety/health", reports.append, qos)
        end = time.monotonic() + 90
        by = lambda: {k: [r for r in reports if r.node == k] for k in EXPECTED}
        while time.monotonic() < end and not all(len(v) >= 25 for v in by().values()):
            rclpy.spin_once(n, timeout_sec=0.1)
        n.destroy_node()
        for name, rs in by().items():
            assert len(rs) >= 25, (name, len(rs))
            assert all(0.0 <= r.compute_ms < float("inf") for r in rs), name
            misses = [r.deadline_misses for r in rs]
            assert misses == sorted(misses), name
            for r in rs:
                ticks = (r.header.stamp.sec + r.header.stamp.nanosec * 1e-9) / 0.05
                assert abs(ticks - round(ticks)) * 0.05 < 1e-6, (name, r.header.stamp)
