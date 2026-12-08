"""launch_testing: ground_truth + safety:=on + supervisor on LiteSim: the watchdog never reports a node the
launch does not start (detection/tracker/planner/fusion) as DEAD (ROS dev container only)."""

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
ABSENT = {"detection_node", "tracker_node", "planner_node", "fusion_localization_node"}


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    stack = launch.actions.ExecuteProcess(
        cmd=["ros2", "launch", "hybrid_av_bringup", "stack.launch.py", "sim:=litesim", "mode:=ground_truth",
             "policy:=constant", "foxglove:=false", "max_ticks:=100000", "safety:=on", "supervisor:=l3"],
        output="screen",
    )  # fmt: skip
    return launch.LaunchDescription([stack, launch_testing.actions.ReadyToTest()])


class TestWatchdogGroundTruth(unittest.TestCase):
    def test_no_dead_row_for_unlaunched_nodes(self):
        rclpy.init()
        n = rclpy.create_node("watchdog_gt_probe")
        rows = []
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
        n.create_subscription(NodeHealth, "/safety/health", lambda m: rows.append(m.node), qos)
        end = time.monotonic() + 60
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
        n.destroy_node()
        rclpy.shutdown()
        assert any(r.endswith((":OK", ":DEAD", ":DEGRADED")) for r in rows), "watchdog published no rows"
        dead = sorted({r for r in rows if r.endswith(":DEAD") and r.split(":")[0] in ABSENT})
        # a launched node (mpc_node) can still read DEAD on a loaded host: timing, not the wiring
        assert not dead, dead
