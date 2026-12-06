"""launch_testing: kill mpc_node mid-episode; litesim_node's late-command stop brakes the car (ROS dev container only).

Separate from test_litesim_node.py because a launch_test file holds one launch description.
"""

import json
import math
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

pytestmark = pytest.mark.ros
KILL_TICK, MAX_TICKS, A_STOP = 100, 600, 2.4
RESULT = Path(tempfile.gettempdir()) / "litesim_late_stop.json"


def _node(executable, sim_time=True, **params):
    return launch_ros.actions.Node(
        package="hybrid_av_nodes", executable=executable, parameters=[{"use_sim_time": sim_time, **params}],
        output="screen",
    )  # fmt: skip


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    RESULT.unlink(missing_ok=True)
    return launch.LaunchDescription(
        [
            _node("policy_node", policy="constant"),
            _node("mpc_node", mode="ground_truth"),
            _node(
                "litesim_node", sim_time=False, scenario="nominal", seed=0, max_ticks=MAX_TICKS,
                command_timeout=0.2, late_stop_after=3, stop_decel_mps2=A_STOP, result_path=str(RESULT),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )  # fmt: skip


class TestLateStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_litesim_stops_in_lane_when_mpc_node_killed(self):
        n = rclpy.create_node("late_stop_tester")
        ticks, speeds, killed = [0], [], []
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=100)

        def on_clock(_):
            ticks[0] += 1
            if ticks[0] == KILL_TICK:
                subprocess.run(["pkill", "-f", "mpc_node"], check=False)
                killed.append(len(speeds))

        n.create_subscription(Clock, "/clock", on_clock, qos)
        n.create_subscription(
            Odometry, "/carla/ego/ground_truth/odom", lambda m: speeds.append(math.hypot(
                m.twist.twist.linear.x, m.twist.twist.linear.y)), qos,
        )  # fmt: skip
        end = time.monotonic() + 240
        while time.monotonic() < end and not RESULT.exists():
            rclpy.spin_once(n, timeout_sec=0.05)
        n.destroy_node()
        assert killed, "episode ended before the kill tick"
        v_kill = speeds[killed[0] - 1]
        assert speeds[-1] < 0.1, f"still moving at {speeds[-1]:.2f} m/s"
        # v/a_stop plus 1 s after the kill, plus the 3 late ticks and command timeouts before the stop starts
        stopped = next(i for i in range(killed[0], len(speeds)) if speeds[i] < 0.1)
        assert (stopped - killed[0]) * 0.05 <= v_kill / A_STOP + 1.0 + 3 * 0.2
        inf = json.loads(RESULT.read_text())["infractions"]
        assert inf["off_road_m"] == 0 and not any(k.startswith("collision") and inf[k] for k in inf)
