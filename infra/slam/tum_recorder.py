"""ROS 2 node (runs inside the SLAM containers): write a TUM trajectory of one method.

tum_recorder.py OUT.tum --odom /topic            nav_msgs/Odometry pose, header stamp
tum_recorder.py OUT.tum --tf map base --on /pc [--on-type pc|scan|info]  tf lookup parent->child at each PointCloud2 stamp of /pc
--cloud /topic --ply FILE.ply                    also accumulate a world-frame cloud topic into a PLY, written on SIGINT (0.25 m voxels)
"""

import argparse

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener


def row(stamp, p, q) -> str:
    return f"{stamp.sec + stamp.nanosec * 1e-9:.9f} {p.x} {p.y} {p.z} {q.x} {q.y} {q.z} {q.w}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--odom")
    ap.add_argument("--tf", nargs=2)
    ap.add_argument("--on")
    ap.add_argument("--on-type", default="pc")
    ap.add_argument("--cloud")
    ap.add_argument("--ply")
    ap.add_argument("--sim-time", action="store_true")
    a = ap.parse_args()
    rclpy.init()
    qos = QoSProfile(
        depth=1000, reliability=ReliabilityPolicy.BEST_EFFORT
    )  # matches best-effort and reliable publishers
    n = Node("tum_recorder", parameter_overrides=[Parameter("use_sim_time", value=a.sim_time)])
    f = open(a.out, "w")  # noqa: SIM115 - lives as long as the node

    if a.odom:

        def on_odom(m):
            f.write(row(m.header.stamp, m.pose.pose.position, m.pose.pose.orientation))
            f.flush()

        n.create_subscription(Odometry, a.odom, on_odom, qos)
    else:
        buf = Buffer()
        TransformListener(buf, n)

        queue = []  # scan stamps waiting for their tf (the SLAM node publishes map->odom a little after the scan)

        def drain():
            while queue:
                st = queue[0]
                try:
                    t = buf.lookup_transform(a.tf[0], a.tf[1], Time.from_msg(st))
                except Exception:  # noqa: BLE001 - not there yet
                    if len(queue) < 50:
                        return
                    queue.pop(0)  # stuck for 50 newer scans: this one never gets a pose
                    continue
                queue.pop(0)
                f.write(row(st, t.transform.translation, t.transform.rotation))
                f.flush()

        n.create_subscription(
            {"info": CameraInfo, "scan": LaserScan}.get(a.on_type, PointCloud2),
            a.on,
            lambda m: queue.append(m.header.stamp),
            qos,
        )
        n.create_timer(0.05, drain)
    pts = []
    if a.cloud:
        n.create_subscription(
            PointCloud2, a.cloud,
            lambda m: pts.append(point_cloud2.read_points_numpy(m, ["x", "y", "z"])), qos)  # fmt: skip
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    if a.cloud and pts:
        v = np.unique(np.round(np.vstack(pts) / 0.25).astype(np.int32), axis=0) * 0.25
        with open(a.ply, "wb") as g:
            g.write(
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n".encode()
            )
            g.write(v.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
