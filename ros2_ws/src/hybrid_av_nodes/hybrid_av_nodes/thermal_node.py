"""thermal_node: CARLA instance image -> synthetic LWIR proxy (mono16 640x360) and its camera_info."""

import array

import numpy as np
import rclpy
from hybrid_av_msgs.msg import TrackArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from hybrid_av.config import load_dataclass
from hybrid_av.sensors.thermal import ThermalConfig
from hybrid_av_nodes import bridge_core as B
from hybrid_av_nodes.health import _repo_path, attach_health
from hybrid_av_nodes.sensor_core import image_array, thermal_frame


class ThermalNode(Node):
    def __init__(self) -> None:
        super().__init__("thermal_node")
        topic = self.declare_parameter("instance_topic", "/carla/ego/camera/front_instance/image").value
        config = self.declare_parameter("config", "").value
        self.cfg = load_dataclass(ThermalConfig, config or _repo_path("configs/sensors/thermal.yaml"))
        self.sun = float(self.declare_parameter("sun_altitude_deg", 45.0).value)
        self.fog = float(self.declare_parameter("fog_density", 0.0).value)
        self.rng = np.random.default_rng(0)
        self.speeds: dict[int, float] | None = (
            None  # None: no ground truth yet, every vehicle counts as moving
        )
        self.pub = self.create_publisher(Image, "/sensors/thermal/image", qos_profile_sensor_data)
        self.info_pub = self.create_publisher(
            CameraInfo, "/sensors/thermal/camera_info", qos_profile_sensor_data
        )
        self.health = attach_health(self)
        self.create_subscription(
            TrackArray,
            "/carla/ground_truth/objects",
            self._on_objects,
            QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10),
        )
        self.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data)

    def _on_objects(self, m: TrackArray) -> None:
        self.speeds = {int(t.id): float(np.hypot(t.velocity.x, t.velocity.y)) for t in m.tracks}

    def _on_image(self, m: Image) -> None:
        with self.health.measure(m.header.stamp):
            inst = image_array(m.data, m.height, m.width)
            speeds = self.speeds
            if speeds is None:  # documented fallback until the instance-id check (B1)
                speeds = {int(i): 1.0 for i in np.unique(inst[..., 1] + 256 * inst[..., 0].astype(np.uint16))}
            img = thermal_frame(inst, speeds, self.sun, self.fog, self.cfg, self.rng)
            w, h = self.cfg.size
            out = Image()
            out.header.stamp, out.header.frame_id = m.header.stamp, "camera_thermal"
            out.height, out.width, out.encoding, out.step = h, w, "mono16", w * 2
            out.data = array.array("B", img.astype("<u2").tobytes())
            self.pub.publish(out)
            ci, info = B.camera_info(w, h, 90.0), CameraInfo()
            info.header = out.header
            info.width, info.height, info.distortion_model = w, h, ci["distortion_model"]
            info.d, info.k, info.r, info.p = ci["d"], ci["k"], ci["r"], ci["p"]
            self.info_pub.publish(info)


def main() -> None:
    rclpy.init()
    node = ThermalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
