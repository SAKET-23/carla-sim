"""fusion_localization_node: KISS-ICP odometry + IMU + wheel (+ GNSS) in a FusionGraph -> /localization/ego_state, TF."""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix
from tf2_ros import TransformBroadcaster

from hybrid_av.localization.graph import GraphConfig
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.fusion_core import FusionCore
from hybrid_av_nodes.health import attach_health


def _tf(stamp, parent, child, x, y, yaw) -> TransformStamped:
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, parent, child
    m.transform.translation.x, m.transform.translation.y = x, y
    C.fill_quat_from_yaw(m.transform.rotation, yaw)
    return m


class FusionLocalizationNode(Node):
    def __init__(self) -> None:
        super().__init__("fusion_localization_node")
        p = lambda n, d: float(self.declare_parameter(n, d).value)
        cfg = GraphConfig(imu_accel_sigma=p("imu_accel_sigma", 0.01), imu_gyro_sigma=p("imu_gyro_sigma", 0.0005),
                          imu_bias_walk=p("imu_bias_walk", 1e-5))  # fmt: skip
        origin = list(
            self.declare_parameter("gnss_origin", [0.0]).value
        )  # [lat, lon, alt]; one element: no GNSS
        self.core = FusionCore(cfg, gnss_origin=origin if len(origin) == 3 else None)
        self.tf = TransformBroadcaster(self)
        self.health = attach_health(self)
        self._odom = (0.0, 0.0, 0.0)  # latest smooth odometry pose x, y, yaw
        self._yaw = C.HeadingUnwrapper()
        self.pub = self.create_publisher(
            Odometry, "/localization/ego_state", QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
        )
        self.create_subscription(Odometry, "/kiss/odometry", self._on_kiss, 10)
        self.create_subscription(Imu, "/carla/ego/imu", self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/carla/ego/wheel_odom", self._on_wheel, qos_profile_sensor_data)
        if self.core.gnss_origin is not None:
            self.create_subscription(NavSatFix, "/carla/ego/gnss", self._on_gnss, qos_profile_sensor_data)
        self.create_timer(0.05, self._publish)  # 20 Hz, sim time

    def _on_kiss(self, m: Odometry) -> None:
        p, t = m.pose.pose.position, C.stamp_to_sec(m.header.stamp)
        self._odom = (p.x, p.y, self._yaw(C.yaw_from_quat(m.pose.pose.orientation)))
        try:
            self.core.on_odom(t, *self._odom)
        except ValueError as e:  # no IMU sample since the last key: skip this key
            self.get_logger().warning(f"odometry key skipped: {e}", throttle_duration_sec=5.0)

    def _on_imu(self, m: Imu) -> None:
        a, w = m.linear_acceleration, m.angular_velocity
        self.core.on_imu(C.stamp_to_sec(m.header.stamp), [a.x, a.y, a.z], [w.x, w.y, w.z])

    def _on_wheel(self, m: Odometry) -> None:
        self.core.on_wheel(C.stamp_to_sec(m.header.stamp), m.twist.twist.linear.x)  # angular z is not used

    def _on_gnss(self, m: NavSatFix) -> None:
        self.core.on_gnss(C.stamp_to_sec(m.header.stamp), m.latitude, m.longitude, m.altitude)

    def _publish(self) -> None:
        if self.core._prev is None:
            return
        stamp = self.get_clock().now().to_msg()
        ego, P = self.core.ego_state(C.stamp_to_sec(stamp))
        out = Odometry()
        out.header.stamp = stamp
        C.fill_odometry(out, ego, "map", "base_link")
        out.pose.covariance = [float(v) for v in P.reshape(-1)]
        self.pub.publish(out)
        ox, oy, oyaw = self._odom  # map -> odom = fused pose o odom pose^-1
        yaw = ego.psi - oyaw
        c, s = math.cos(yaw), math.sin(yaw)
        mx, my = ego.x - (c * ox - s * oy), ego.y - (s * ox + c * oy)
        self.tf.sendTransform(
            [_tf(stamp, "map", "odom", mx, my, yaw), _tf(stamp, "odom", "base_link", ox, oy, oyaw)]
        )


def main() -> None:
    rclpy.init()
    node = FusionLocalizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
