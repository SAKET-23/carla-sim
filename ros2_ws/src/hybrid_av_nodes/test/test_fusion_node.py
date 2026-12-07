"""launch_testing: fusion_localization_node (ROS dev container with gtsam only) and the launch switch."""

import importlib.util
import math
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

pytestmark = pytest.mark.ros
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
LAUNCH = Path(__file__).resolve().parents[2] / "hybrid_av_bringup/launch/stack.launch.py"


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    node = launch_ros.actions.Node(
        package="hybrid_av_nodes", executable="fusion_localization_node", name="fusion_localization_node",
        parameters=[{"use_sim_time": False}], output="screen",
    )  # fmt: skip
    return launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()])


def _stamp(m, t):
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int((t % 1) * 1e9)


@unittest.skipUnless(importlib.util.find_spec("gtsam"), "gtsam has no linux-aarch64 wheel (x86_64 CI only)")
class TestFusionNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.n = rclpy.create_node("fusion_probe")
        cls.out = []
        cls.n.create_subscription(Odometry, "/localization/ego_state", cls.out.append, RELIABLE)
        cls.kiss = cls.n.create_publisher(Odometry, "/kiss/odometry", RELIABLE)
        cls.imu = cls.n.create_publisher(Imu, "/carla/ego/imu", RELIABLE)
        cls.wheel = cls.n.create_publisher(Odometry, "/carla/ego/wheel_odom", RELIABLE)

    @classmethod
    def tearDownClass(cls):
        cls.n.destroy_node()
        rclpy.shutdown()

    def _feed(self, t0, t1, odom=True, dt=0.05):
        """Synthetic straight run at 6 m/s; the clock of the stamps is the wall clock (use_sim_time False)."""
        t = t0
        while t < t1:
            imu = Imu()
            _stamp(imu, t)
            imu.linear_acceleration.z = 9.81
            self.imu.publish(imu)
            if odom:
                o = Odometry()
                _stamp(o, t)
                o.pose.pose.position.x = 6.0 * (t - self.t_start)
                o.pose.pose.orientation.w = 1.0
                self.kiss.publish(o)
            w = Odometry()
            _stamp(w, t)
            w.twist.twist.linear.x, w.twist.twist.angular.z = 6.0, 2.0
            self.wheel.publish(w)
            rclpy.spin_once(self.n, timeout_sec=0.0)
            time.sleep(dt)
            t = time.time()

    def test_node_publishes_with_covariance(self):
        self.t_start = time.time()
        self.out.clear()
        self._feed(self.t_start, self.t_start + 4.0)
        self.assertGreaterEqual(len(self.out) / 4.0, 15.0)
        diag = [self.out[-1].pose.covariance[7 * i] for i in range(6)]
        self.assertTrue(all(math.isfinite(d) and d > 0 for d in diag), diag)

    def test_node_survives_stale_odometry(self):
        self.t_start = time.time()
        self._feed(self.t_start, self.t_start + 2.0)
        before = self.out[-1].pose.covariance[0]
        self.out.clear()
        self._feed(time.time(), time.time() + 2.0, odom=False)  # odometry stops for 2 s
        self.assertGreater(len(self.out), 20)
        self.assertGreater(self.out[-1].pose.covariance[0], before)


def test_default_launch_unchanged():
    spec = importlib.util.spec_from_file_location("stack_launch", LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def execs(**over):
        ctx = SimpleNamespace(launch_configurations={**mod.ARGS, **over})
        return sorted(n.node_executable for n in mod._nodes(ctx) if hasattr(n, "node_executable"))

    base = execs()
    assert (
        "localization_node" in base and "fusion_localization_node" not in base and "kiss_icp_node" not in base
    )
    assert execs(localization="ground_truth") == base
    fused = execs(localization="fused")
    assert (
        "fusion_localization_node" in fused and "localization_node" not in fused and "kiss_icp_node" in fused
    )
    assert "localization_node" in execs(localization="kiss") and "kiss_icp_node" in execs(localization="kiss")
