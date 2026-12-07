"""fleet_map_node (mapping:=local+fleet): /fleet/v<i>/lidar/points + /fleet/v<i>/odom -> /map/fleet at 1 Hz."""

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField

from hybrid_av_nodes import convert as C
from hybrid_av_nodes.fleet_map_core import FleetMapCore
from hybrid_av_nodes.stamp_sync import StampSync


class FleetMapNode(Node):
    def __init__(self) -> None:
        super().__init__("fleet_map_node")
        p = self.declare_parameter
        n = int(p("fleet", 2).value)
        self.core = FleetMapCore(
            float(p("delay_s", float("inf")).value),
            float(p("loss", 0.0).value),
            float(p("mount_z", 1.9).value),
        )
        reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
        self.pub = self.create_publisher(
            PointCloud2, "/map/fleet", QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=1)
        )
        self.sync = [StampSync(("cloud", "odom")) for _ in range(n)]
        for i in range(n):
            self.create_subscription(
                PointCloud2, f"/fleet/v{i}/lidar/points", lambda m, i=i: self._add(i, "cloud", m),
                qos_profile_sensor_data,
            )  # fmt: skip
            self.create_subscription(
                Odometry, f"/fleet/v{i}/odom", lambda m, i=i: self._add(i, "odom", m), reliable
            )
        self.create_timer(1.0, self._publish)

    def _add(self, i: int, key: str, m) -> None:
        s = self.sync[i].add(key, C.stamp_to_sec(m.header.stamp), m)
        if s is None:
            return
        q = s["odom"].pose.pose
        pose = (q.position.x, q.position.y, C.yaw_from_quat(q.orientation))
        stamp = C.stamp_to_sec(s["cloud"].header.stamp)
        self.core.scan(
            i, C.xyzi_from_pointcloud2(s["cloud"]), pose, stamp, self.get_clock().now().nanoseconds * 1e-9
        )

    def _publish(self) -> None:
        if not self.core.map.n_blocks:
            return
        m = PointCloud2()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        C.fill_voxel_cloud(m, self.core.cloud(), PointField)
        self.pub.publish(m)


def main() -> None:
    rclpy.init()
    node = FleetMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
