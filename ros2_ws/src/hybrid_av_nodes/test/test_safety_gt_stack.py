"""launch_testing: ground_truth + safety:=on + supervisor on LiteSim (ROS dev container only).
The supervisor must receive an ego state (localization_node republishes the GT pose): it publishes, has no
MRM from lost ego/sensors, and reaches a minimal-risk state once the controller is killed."""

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
from hybrid_av_msgs.msg import SupervisorState
from rclpy.qos import QoSProfile, ReliabilityPolicy

pytestmark = pytest.mark.ros


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    stack = launch.actions.ExecuteProcess(
        cmd=["ros2", "launch", "hybrid_av_bringup", "stack.launch.py", "sim:=litesim", "mode:=ground_truth",
             "policy:=constant", "foxglove:=false", "max_ticks:=4000", "safety:=on", "supervisor:=l3"],
        output="screen",
    )  # fmt: skip
    return launch.LaunchDescription([stack, launch_testing.actions.ReadyToTest()])


class TestSafetyGroundTruth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def _states(self, seconds):
        n = rclpy.create_node("safety_gt_probe")
        got = []
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=100)
        n.create_subscription(
            SupervisorState, "/safety/supervisor", lambda m: got.append(m.state + ":" + m.cause), qos
        )
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
        n.destroy_node()
        return got

    # unittest runs tests alphabetically: the 1_ test needs the live mpc_node the 2_ test kills
    def test_2_killed_controller_reaches_tor_or_mrm(self):
        time.sleep(5)
        subprocess.run(["pkill", "-f", "mpc_node"], check=False)
        states = self._states(30)
        assert any(x.split(":")[0] in ("TOR", "MRM", "MRM_IMMEDIATE") for x in states), sorted(set(states))

    def test_1_nominal_publishes_and_no_mrm(self):
        states = self._states(15)
        assert len(states) > 20, "supervisor never published (no ego state)"
        # The container's mpc_node takes ~14 ms against the 10 ms deadline, so "compute" can legitimately fire
        # (a timing gap of the dev container, not of the wiring): every other MRM cause must be absent.
        bad = [x for x in states if x.startswith("MRM") and x.split(":")[1] != "compute"]
        assert not bad, sorted(set(bad))
