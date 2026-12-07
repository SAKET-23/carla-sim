"""detection_node with paint:=oracle and the gt detector: boxes unchanged, painted array width 13 (A8)."""

import time
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import numpy as np
import pytest
import rclpy
from hybrid_av_msgs.msg import Track, TrackArray
from hybrid_av_nodes import convert as C
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2, PointField
from vision_msgs.msg import Detection3DArray

from hybrid_av.types import EgoState, ObjectClass, ObjectState

RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
RIG = str(Path(__file__).parents[4] / "configs/sensors/carla_rig.yaml")


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    node = launch_ros.actions.Node(
        package="hybrid_av_nodes", executable="detection_node", output="screen",
        parameters=[{"backend": "gt", "paint": "oracle", "rig": RIG}],
    )  # fmt: skip
    return launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()]), {"node": node}


class TestDetectionPaint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_detection_node_paint_oracle_transparent_for_gt_detector(self, proc_output, node):
        n = rclpy.create_node("paint_tester")
        dets = []
        n.create_subscription(Detection3DArray, "/perception/detections3d", dets.append, RELIABLE)
        pubs = {
            "img": n.create_publisher(
                Image, "/carla/ego/camera/front_semantic/image", qos_profile_sensor_data
            ),
            "lidar": n.create_publisher(PointCloud2, "/carla/ego/lidar/points", qos_profile_sensor_data),
            "objects": n.create_publisher(TrackArray, "/carla/ground_truth/objects", RELIABLE),
            "odom": n.create_publisher(Odometry, "/carla/ego/ground_truth/odom", RELIABLE),
        }
        end = time.monotonic() + 30
        while time.monotonic() < end and not all(p.get_subscription_count() for p in pubs.values()):
            rclpy.spin_once(n, timeout_sec=0.05)
        time.sleep(1.5)
        mount = np.array(
            next(t for _, c, t in __import__("hybrid_av_nodes.rig", fromlist=["x"]).load_rig(RIG).static_transforms if c == "lidar_top")
        )  # fmt: skip
        ns = 0
        for k in range(3):
            ns = k * 50_000_000
            img = Image()
            img.height = img.width = 8
            img.encoding, img.step = "mono8", 8
            img.data = bytes([10] * 64)  # CARLA tag 10 = Vehicles
            img.header.stamp.sec, img.header.stamp.nanosec = 1, ns
            pubs["img"].publish(img)
            xs = np.linspace(8.5, 11.5, 20) - mount[0]  # lidar frame; the node shifts it to base_link
            pts = np.column_stack(
                [xs, np.linspace(-0.5, 0.5, 20) - mount[1], np.full(20, 0.75 - mount[2]), np.ones(20)]
            )
            m = PointCloud2()
            C.fill_pointcloud2(m, pts.astype(np.float32), ("x", "y", "z", "intensity"), PointField)
            m.header.stamp.sec, m.header.stamp.nanosec = 1, ns
            pubs["lidar"].publish(m)
            car = ObjectState(id=1, cls=ObjectClass.CAR, x=10.0, y=0.0, z=0.75, yaw=0.0, length=4.5, width=2.0,
                              height=1.5, vx=0.0, vy=0.0, pos_cov=None)  # fmt: skip
            objs = TrackArray()
            C.fill_track_array(objs, [car], Track)
            objs.header.stamp.sec, objs.header.stamp.nanosec = 1, ns
            pubs["objects"].publish(objs)
            odom = Odometry()
            C.fill_odometry(
                odom, EgoState(t=0.0, x=0.0, y=0.0, psi=0.0, vx=0.0, vy=0.0, r=0.0), "map", "base_link"
            )
            odom.header.stamp.sec, odom.header.stamp.nanosec = 1, ns
            pubs["odom"].publish(odom)
            end = time.monotonic() + 30
            while time.monotonic() < end and len(dets) <= k:
                rclpy.spin_once(n, timeout_sec=0.05)
        n.destroy_node()
        assert len(dets) >= 3 and all(len(d.detections) == 1 for d in dets)  # same as paint:=none
        assert proc_output.waitFor("painted array width 13", process=node, timeout=10)
