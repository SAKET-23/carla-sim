"""prediction_node: /perception/tracks3d -> /perception/predictions (+ markers). No lane graph yet: physics hypotheses."""

import rclpy
from hybrid_av_msgs.msg import PredictedObject, PredictedObjectArray, TrackArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

from hybrid_av.config import load_dataclass
from hybrid_av.prediction.blend import PredictionConfig
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import attach_health
from hybrid_av_nodes.prediction_core import predictions_for


class PredictionNode(Node):
    def __init__(self) -> None:
        super().__init__("prediction_node")
        config = self.declare_parameter("config", "").value
        self.cfg = load_dataclass(PredictionConfig, config) if config else PredictionConfig()
        self.health = attach_health(self)
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        self.pub = self.create_publisher(PredictedObjectArray, "/perception/predictions", reliable(10))
        self.marker_pub = self.create_publisher(MarkerArray, "/perception/predictions/markers", reliable(1))
        self.create_subscription(TrackArray, "/perception/tracks3d", self._on_tracks, reliable(10))

    def _on_tracks(self, m) -> None:
        with self.health.measure(m.header.stamp):
            out = PredictedObjectArray()
            predictions_for(m, out, PredictedObject, self.cfg)
            self.pub.publish(out)
            self.marker_pub.publish(MarkerArray(markers=C.prediction_markers(out, Marker)))


def main() -> None:
    rclpy.init()
    node = PredictionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
