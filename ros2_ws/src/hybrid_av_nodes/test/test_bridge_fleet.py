"""CarlaBridge fleet topics from the fake fleet datum shape (ROS dev container)."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from hybrid_av_nodes.carla_bridge import CarlaBridge

pytestmark = pytest.mark.ros


def _bridge(**params):
    rclpy.init(args=["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))])
    return CarlaBridge()


def _fleet_topics(node):
    return {p.topic_name for p in node.publishers if p.topic_name.startswith("/fleet/")}


def test_bridge_publishes_fleet_topics_for_n_vehicles():
    node = _bridge(fleet=2)
    try:
        assert _fleet_topics(node) == {f"/fleet/v{i}/{s}" for i in (0, 1) for s in ("lidar/points", "odom")}
        got = {}
        for p in node.publishers:
            p.publish = lambda m, t=p.topic_name: got.setdefault(t, []).append(m)
        raw = np.zeros((10, 4), np.float32).tobytes()
        datum = NS(raw_data=raw)
        node._publish_fleet(
            {0: (datum, (1.0, 2.0, 0.0)), 1: (datum, (3.0, 4.0, 0.0))}, node.get_clock().now().to_msg()
        )
        assert set(got) == _fleet_topics(node)
        assert (
            got["/fleet/v1/odom"][0].pose.pose.position.x == 3.0
            and got["/fleet/v0/lidar/points"][0].width == 10
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_fleet_zero_adds_nothing():
    node = _bridge()
    try:
        assert not _fleet_topics(node)
        assert node.fleet_pubs == [] and node.fleet_spawns == []
    finally:
        node.destroy_node()
        rclpy.shutdown()
