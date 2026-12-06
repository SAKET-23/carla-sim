"""prediction_node in the ROS dev container: constructs, reports health (host tests: test_prediction_core.py)."""

import pytest

pytest.importorskip("rclpy")
pytestmark = pytest.mark.ros


def test_node_reports_health():
    import rclpy
    from hybrid_av_msgs.msg import NodeHealth
    from hybrid_av_nodes.prediction_node import PredictionNode

    rclpy.init()
    try:
        node = PredictionNode()
        got = []
        node.create_subscription(NodeHealth, "/safety/health", got.append, 10)
        with node.health.measure(node.get_clock().now().to_msg()):
            pass
        rclpy.spin_once(node, timeout_sec=0.5)
        assert got and got[0].node == "prediction_node"
        node.destroy_node()
    finally:
        rclpy.shutdown()
