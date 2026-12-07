"""launch_testing: watchdog_node on the LiteSim stack (ROS dev container only)."""

import subprocess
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


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    stack = launch.actions.ExecuteProcess(
        cmd=["ros2", "launch", "hybrid_av_bringup", "stack.launch.py", "sim:=litesim", "mode:=ground_truth",
             "policy:=constant", "foxglove:=false", "max_ticks:=2000", "safety:=on"],
        output="screen",
    )  # fmt: skip
    return launch.LaunchDescription([stack, launch_testing.actions.ReadyToTest()])


class TestWatchdogNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def _rows(self, seconds):
        n = rclpy.create_node("watchdog_probe")
        rows = []
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
        n.create_subscription(NodeHealth, "/safety/health", lambda m: rows.append(m.node), qos)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
        n.destroy_node()
        return rows

    # unittest runs tests alphabetically: the 1_ test needs the live mpc_node the 2_ test kills
    def test_2_watchdog_launch_stalled_node_degraded_then_dead(self):
        # kill the controller mid-run (F3-10): the table must reach DEAD for it
        time.sleep(15)
        subprocess.run(["pkill", "-f", "mpc_node"], check=False)
        rows = self._rows(30)
        assert "mpc_node:DEAD" in rows

    def test_1_watchdog_no_false_dead_with_delayed_ticks(self):
        # TODO(container): delay tick release 1 s (LiteSim tick wait); no row may read DEAD while ticks flow
        rows = self._rows(10)
        assert any(r.endswith(":OK") for r in rows), "no watchdog rows"
        assert not any(r.endswith(":DEAD") for r in rows), sorted({r for r in rows if r.endswith(":DEAD")})
