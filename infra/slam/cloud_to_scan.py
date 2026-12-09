"""ROS 2 node: horizontal slice of a 3D LiDAR cloud as a 2D LaserScan for slam_toolbox (nearest return per 0.5 degree bin).

usage: cloud_to_scan.py [zmin zmax]  -- /velodyne_points -> /scan, reliable QoS (pointcloud_to_laserscan publishes best-effort only,
which slam_toolbox's reliable subscription never receives). KITTI: the sensor is 1.73 m above the road, so -1.0 m keeps cars and walls, drops the road.
"""

import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2

N_BINS, R_MIN, R_MAX = 720, 1.0, 60.0


def main() -> None:
    zmin, zmax = (float(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (-1.0, 0.5)
    rclpy.init()
    n = Node("cloud_to_scan", parameter_overrides=[Parameter("use_sim_time", value=True)])
    pub = n.create_publisher(LaserScan, "/scan", 10)

    def on_cloud(m: PointCloud2) -> None:
        a = point_cloud2.read_points(m, ["x", "y", "z"], skip_nans=True)
        p = np.c_[a["x"], a["y"], a["z"]]
        r = np.hypot(p[:, 0], p[:, 1])
        k = (p[:, 2] >= zmin) & (p[:, 2] <= zmax) & (r >= R_MIN) & (r <= R_MAX)
        ranges = np.full(N_BINS, np.inf, np.float32)
        b = ((np.arctan2(p[k, 1], p[k, 0]) + np.pi) / (2 * np.pi) * N_BINS).astype(int) % N_BINS
        np.minimum.at(ranges, b, r[k].astype(np.float32))
        s = LaserScan(
            header=m.header,
            angle_min=-np.pi,
            angle_max=np.pi - 2 * np.pi / N_BINS,
            angle_increment=2 * np.pi / N_BINS,
        )
        s.scan_time, s.range_min, s.range_max, s.ranges = 0.1, R_MIN, R_MAX, ranges.tolist()
        pub.publish(s)

    n.create_subscription(PointCloud2, "/velodyne_points", on_cloud, 10)
    rclpy.spin(n)


if __name__ == "__main__":
    main()
