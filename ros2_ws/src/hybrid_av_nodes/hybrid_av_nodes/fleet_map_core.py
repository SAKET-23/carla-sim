"""fleet_map_node core: per-vehicle LiDAR scan + pose -> one map-frame FleetMap. No rclpy."""

import math

import numpy as np

from hybrid_av.mapping.fleet_map import FleetMap


def lidar_to_map(pts_lidar, pose, mount_z: float):
    """Lidar-frame points (N, >=3) of a vehicle at pose (x, y, yaw) in `map` -> ((N, 3) map points, sensor origin)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(pts_lidar, np.float64)[:, :3]
    return (
        np.c_[x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1], p[:, 2] + mount_z],
        np.array([x, y, mount_z]),
    )


class FleetMapCore:
    def __init__(self, delay_s=float("inf"), loss=0.0, mount_z=1.9, seed=0) -> None:
        self.map, self.mount_z = FleetMap(delay_s=delay_s, loss=loss, seed=seed), mount_z

    def scan(self, vehicle_id, pts_lidar, pose, stamp: float, now: float) -> None:
        if len(pts_lidar):
            p, o = lidar_to_map(pts_lidar, pose, self.mount_z)
            self.map.integrate(vehicle_id, p, o, stamp, now)

    def cloud(self) -> np.ndarray:
        return self.map.to_pointcloud()
