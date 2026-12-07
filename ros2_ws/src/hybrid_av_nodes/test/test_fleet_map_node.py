"""fleet_map_node in the ROS dev container (core logic: test_fleet_map_core.py)."""

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytestmark = pytest.mark.ros


def _scan_msg(node, stamp):
    from hybrid_av_nodes import convert as C
    from sensor_msgs.msg import PointCloud2, PointField

    wy, wz = np.meshgrid(np.linspace(-3, 3, 40), np.linspace(-1.6, -0.9, 5))
    pts = np.c_[np.full(wy.size, 8.0), wy.ravel(), wz.ravel(), np.ones(wy.size)]
    m = PointCloud2()
    C.fill_stamp(m.header.stamp, stamp)
    C.fill_pointcloud2(m, pts, ("x", "y", "z", "intensity"), PointField)
    return m


def _odom_msg(y, stamp):
    from hybrid_av_nodes import convert as C
    from nav_msgs.msg import Odometry

    from hybrid_av.types import EgoState

    m = Odometry()
    C.fill_stamp(m.header.stamp, stamp)
    C.fill_odometry(m, EgoState(stamp, 0.0, y, 0.0, 0.0, 0.0, 0.0), "map", "fleet_base_link")
    return m


def _node(**params):
    import rclpy
    from hybrid_av_nodes.fleet_map_node import FleetMapNode

    rclpy.init(args=["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))])
    return FleetMapNode()


def test_fleet_map_node_publishes_after_two_vehicles():
    import rclpy
    from hybrid_av_nodes import convert as C

    node = _node(fleet=2)
    try:
        got = []
        node.pub.publish = got.append
        node._publish()
        assert got == []  # nothing integrated yet
        for i, y in enumerate((0.0, 30.0)):
            node._add(i, "cloud", _scan_msg(node, 1.0))
            node._add(i, "odom", _odom_msg(y, 1.0))
        node._publish()
        pts = C.xyz_from_pointcloud2(got[0])
        assert got[0].header.frame_id == "map" and pts[:, 1].max() > 25.0 and pts[:, 1].min() < 5.0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_node_delay_and_loss_params_applied():
    import rclpy

    node = _node(fleet=1, delay_s=0.25, loss=0.5)
    try:
        assert node.core.map.delay_s == 0.25 and node.core.map.loss == 0.5
    finally:
        node.destroy_node()
        rclpy.shutdown()
