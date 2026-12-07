"""mapping_node (mapping:=local): lidar + ego + tracks + radar (+ /map/fleet) -> /map/costmap, /map/dynamic, /map/voxels."""

import numpy as np
import rclpy
from hybrid_av_msgs.msg import TrackArray
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

from hybrid_av.config import load_dataclass
from hybrid_av.mapping.config import MappingConfig
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import attach_health
from hybrid_av_nodes.mapping_core import MappingCore, objects_map_to_odom
from hybrid_av_nodes.rig import enabled_radars, lidar_to_base, load_rig
from hybrid_av_nodes.stamp_sync import StampSync

_SIDES = ("front", "rear", "left", "right")
_VOXEL_EVERY = 5  # costmap cycles per voxel cloud: 10 Hz -> 2 Hz


class MappingNode(Node):
    def __init__(self) -> None:
        super().__init__("mapping_node")
        p = self.declare_parameter
        config, rig, self.fleet_on = p("config", "").value, p("rig", "").value, p("fleet", False).value
        cfg = load_dataclass(MappingConfig, config) if config else MappingConfig()
        radars = enabled_radars(rig) if rig else []
        self.sides = tuple(r.sensor_id for r in radars) if rig else _SIDES
        self.mount = (
            next(t for _, c, t in load_rig(rig).static_transforms if c == "lidar_top") if rig else None
        )
        self.core = MappingCore(cfg, self.mount or (0.0, 0.0, 0.0), {r.sensor_id: r for r in radars})
        self.unwrap = C.HeadingUnwrapper()
        self.health = attach_health(self)
        self.sync = StampSync(("cloud", "ego", "tracks", *(f"radar_{s}" for s in self.sides)))
        self.fleet = None
        self.n = 0
        self.tf = Buffer()
        TransformListener(self.tf, self)
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        self.cost_pub = self.create_publisher(OccupancyGrid, "/map/costmap", reliable(1))
        self.dyn_pub = self.create_publisher(OccupancyGrid, "/map/dynamic", reliable(1))
        self.vox_pub = self.create_publisher(PointCloud2, "/map/voxels", reliable(1))
        self.create_subscription(
            PointCloud2, "/carla/ego/lidar/points", lambda m: self._add("cloud", m), qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, "/localization/ego_state", lambda m: self._add("ego", m), reliable(10)
        )
        self.create_subscription(
            TrackArray, "/perception/tracks3d", lambda m: self._add("tracks", m), reliable(10)
        )
        for side in self.sides:
            self.create_subscription(
                PointCloud2, f"/carla/ego/radar/{side}", lambda m, k=f"radar_{side}": self._add(k, m),
                qos_profile_sensor_data,
            )  # fmt: skip
        if self.fleet_on:
            self.create_subscription(PointCloud2, "/map/fleet", self._on_fleet, reliable(1))

    def _on_fleet(self, m) -> None:
        self.fleet = C.xyz_from_pointcloud2(m) if m.width else None

    def _add(self, key: str, m) -> None:
        s = self.sync.add(key, C.stamp_to_sec(m.header.stamp), m)
        if s is None:
            return
        with self.health.measure(s["cloud"].header.stamp):
            self._map(s)

    def _m2o(self, stamp) -> tuple[float, float, float]:
        try:
            t = self.tf.lookup_transform("map", "odom", stamp).transform
        except TransformException:
            return (0.0, 0.0, 0.0)
        return t.translation.x, t.translation.y, C.yaw_from_quat(t.rotation)

    def _map(self, s: dict) -> None:
        cloud = s["cloud"]
        pts = C.xyzi_from_pointcloud2(cloud)
        if self.mount is not None:
            pts = lidar_to_base(pts, self.mount)
        ego = C.ego_from_odometry(s["ego"], self.unwrap)
        m2o = self._m2o(cloud.header.stamp)
        tracks = objects_map_to_odom(C.objects_from_track_array(s["tracks"]), m2o)
        radar = [
            d for side in self.sides if s[f"radar_{side}"].width
            for d in C.radar_from_pointcloud2(s[f"radar_{side}"], side)
        ]  # fmt: skip
        out = self.core.step(pts, ego, tracks, radar, C.stamp_to_sec(cloud.header.stamp), self.fleet, m2o)
        cm = out.costmap
        for pub, data in ((self.cost_pub, C.occupancy_data(cm.cost, cm.z_min)),
                          (self.dyn_pub, np.where(cm.dynamic, 100, 0).astype(np.int8))):  # fmt: skip
            g = OccupancyGrid()
            g.header.stamp = cloud.header.stamp
            C.fill_occupancy_grid(g, data, cm.res, cm.origin, "odom")
            pub.publish(g)
        self.n += 1
        if self.n % _VOXEL_EVERY == 1:
            v = PointCloud2()
            v.header.stamp, v.header.frame_id = cloud.header.stamp, "odom"
            C.fill_voxel_cloud(v, out.voxels, PointField)
            self.vox_pub.publish(v)


def main() -> None:
    rclpy.init()
    node = MappingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
