"""launch_testing: stereo_node and thermal_node on synthetic data (ROS dev container only)."""

import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import numpy as np
import pytest
import rclpy
from hybrid_av_msgs.msg import NodeHealth
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

from hybrid_av.sensors.stereo import synth_pair

pytestmark = pytest.mark.ros
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
W, H = 960, 540


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    nodes = [
        launch_ros.actions.Node(package="hybrid_av_nodes", executable=e, output="screen")
        for e in ("stereo_node", "thermal_node")
    ]
    return launch.LaunchDescription([*nodes, launch_testing.actions.ReadyToTest()])


def rgb(a, stamp_ns):
    m = Image()
    m.header.stamp.sec, m.header.stamp.nanosec = 1, stamp_ns
    m.height, m.width, m.encoding, m.step = a.shape[0], a.shape[1], "rgb8", a.shape[1] * 3
    m.data = np.repeat(a[..., None], 3, 2).tobytes()
    return m


class TestSensorNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def spin_until(self, n, cond, timeout=30.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end and not cond():
            rclpy.spin_once(n, timeout_sec=0.05)
        assert cond()

    def stereo_io(self):
        n = rclpy.create_node("stereo_tester")
        out = {"depth": [], "points": [], "health": []}
        n.create_subscription(Image, "/sensors/stereo/depth", out["depth"].append, qos_profile_sensor_data)
        n.create_subscription(
            PointCloud2, "/sensors/stereo/points", out["points"].append, qos_profile_sensor_data
        )
        n.create_subscription(NodeHealth, "/safety/health", out["health"].append, RELIABLE)
        info = n.create_publisher(CameraInfo, "/carla/ego/camera/front/camera_info", RELIABLE)
        left = n.create_publisher(Image, "/carla/ego/camera/front/image", qos_profile_sensor_data)
        right = n.create_publisher(Image, "/carla/ego/camera/front_right/image", qos_profile_sensor_data)
        ci = CameraInfo()
        ci.width, ci.height, ci.k[0] = W, H, 480.0
        for _ in range(20):  # wait for the node's subscriptions to match
            info.publish(ci)
            rclpy.spin_once(n, timeout_sec=0.05)
        return n, out, left, right

    def send(self, n, left, right, a, b, k):
        left.publish(rgb(a, k * 50_000_000))
        right.publish(rgb(b, k * 50_000_000))
        rclpy.spin_once(n, timeout_sec=0.05)

    def test_stereo_node_depth_from_synthetic_pair(self):
        n, out, left, right = self.stereo_io()
        a, b = synth_pair(np.full((H, W), 259.2 / 12), 480.0, 0.54, np.random.default_rng(0))
        for k in range(4):
            self.send(n, left, right, a, b, k)
        self.spin_until(n, lambda: out["depth"])
        d = np.frombuffer(out["depth"][0].data, "<f4")
        assert abs(np.nanmedian(d) - 21.6) < 0.5

    def test_stereo_node_stamp_is_left_stamp(self):
        n, out, left, right = self.stereo_io()
        a, b = synth_pair(np.full((H, W), 21.6), 480.0, 0.54, np.random.default_rng(0))
        for k in range(20):
            self.send(n, left, right, a, b, k)
        self.spin_until(n, lambda: len(out["depth"]) >= 10)
        assert len(out["depth"]) == len(out["points"]) == 10
        assert [m.header.stamp.nanosec for m in out["depth"]] == [k * 100_000_000 % 10**9 for k in range(10)]
        assert out["depth"][0].header.stamp == out["points"][0].header.stamp

    def test_stereo_node_empty_cloud_on_blank_pair(self):
        n, out, left, right = self.stereo_io()
        g = np.full((H, W), 128, np.uint8)
        for k in range(4):
            self.send(n, left, right, g, g, k)
        self.spin_until(n, lambda: out["points"])
        assert out["points"][0].width == 0
        self.send(n, left, right, g, g, 9)  # still alive

    def test_thermal_node_outputs_640x360(self):
        n = rclpy.create_node("thermal_tester")
        imgs, infos = [], []
        n.create_subscription(Image, "/sensors/thermal/image", imgs.append, qos_profile_sensor_data)
        n.create_subscription(
            CameraInfo, "/sensors/thermal/camera_info", infos.append, qos_profile_sensor_data
        )
        pub = n.create_publisher(Image, "/carla/ego/camera/front_instance/image", qos_profile_sensor_data)
        m = Image()
        m.height, m.width, m.encoding, m.step = 720, 1280, "bgra8", 1280 * 4
        m.data = np.zeros((720, 1280, 4), np.uint8).tobytes()
        end = time.monotonic() + 30
        while time.monotonic() < end and not (imgs and infos):
            pub.publish(m)
            rclpy.spin_once(n, timeout_sec=0.1)
        assert (imgs[0].width, imgs[0].height, imgs[0].encoding) == (640, 360, "mono16")
        assert (infos[0].k[0], infos[0].k[2], infos[0].k[5]) == (320.0, 320.0, 180.0)

    def test_sensor_nodes_publish_health(self):
        n, out, left, right = self.stereo_io()
        a, b = synth_pair(np.full((H, W), 21.6), 480.0, 0.54, np.random.default_rng(0))
        pub = n.create_publisher(Image, "/carla/ego/camera/front_instance/image", qos_profile_sensor_data)
        m = Image()
        m.height, m.width, m.encoding, m.step = 720, 1280, "bgra8", 1280 * 4
        m.data = np.zeros((720, 1280, 4), np.uint8).tobytes()
        end = time.monotonic() + 30
        while time.monotonic() < end and {h.node for h in out["health"]} < {"stereo_node", "thermal_node"}:
            pub.publish(m)
            self.send(n, left, right, a, b, int(time.monotonic() * 20) % 20)
        assert {h.node for h in out["health"]} >= {"stereo_node", "thermal_node"}
