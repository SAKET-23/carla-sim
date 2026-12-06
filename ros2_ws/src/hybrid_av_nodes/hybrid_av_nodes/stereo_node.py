"""stereo_node: left/right camera pair -> SGBM depth (32FC1 m) and pseudo-LiDAR cloud, at 20 / rate_divisor Hz."""

import array

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import attach_health
from hybrid_av_nodes.sensor_core import STEREO_SIZE, image_array, stereo_cloud
from hybrid_av_nodes.stamp_sync import StampSync


class StereoNode(Node):
    def __init__(self) -> None:
        super().__init__("stereo_node")
        left = self.declare_parameter("left_topic", "/carla/ego/camera/front/image").value
        right = self.declare_parameter("right_topic", "/carla/ego/camera/front_right/image").value
        self.baseline = float(self.declare_parameter("baseline", 0.54).value)
        self.max_range = float(self.declare_parameter("max_range", 60.0).value)
        self.divisor = int(self.declare_parameter("rate_divisor", 2).value)
        self.fx: float | None = None  # at STEREO_SIZE width, from the left camera_info
        self.sync, self.pairs = StampSync(["l", "r"]), 0
        self.depth_pub = self.create_publisher(Image, "/sensors/stereo/depth", qos_profile_sensor_data)
        self.points_pub = self.create_publisher(
            PointCloud2, "/sensors/stereo/points", qos_profile_sensor_data
        )
        self.health = attach_health(self)
        reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=1)
        for qos in (reliable, qos_profile_sensor_data):  # camera_info may be either
            self.create_subscription(CameraInfo, left.rsplit("/", 1)[0] + "/camera_info", self._on_info, qos)
        for key, topic in (("l", left), ("r", right)):
            self.create_subscription(
                Image, topic, lambda m, k=key: self._on_image(k, m), qos_profile_sensor_data
            )

    def _on_info(self, m: CameraInfo) -> None:
        self.fx = m.k[0] * STEREO_SIZE[0] / m.width if m.width else m.k[0]

    def _on_image(self, key: str, m: Image) -> None:
        pair = self.sync.add(key, C.stamp_to_sec(m.header.stamp), m)
        if pair is None or self.fx is None:
            return
        self.pairs += 1
        if (self.pairs - 1) % self.divisor:
            return
        with self.health.measure(pair["l"].header.stamp):
            self._process(pair["l"], pair["r"])

    def _process(self, left: Image, right: Image) -> None:
        img = [image_array(i.data, i.height, i.width) for i in (left, right)]
        depth, pts = stereo_cloud(*img, self.fx, self.baseline, self.max_range)
        d = Image()
        d.header.stamp, d.header.frame_id = left.header.stamp, "camera_front_optical"
        d.height, d.width, d.encoding, d.step = depth.shape[0], depth.shape[1], "32FC1", depth.shape[1] * 4
        d.data = array.array("B", np.ascontiguousarray(depth, "<f4").tobytes())
        self.depth_pub.publish(d)
        c = PointCloud2()
        c.header = d.header
        C.fill_pointcloud2(c, pts, ("x", "y", "z"), PointField)
        self.points_pub.publish(c)


def main() -> None:
    rclpy.init()
    node = StereoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
