"""fault_relay_node (test tooling): republishes one sensor topic with dropout, frozen or blind faults applied.

Time is the message's own stamp (sim time). Parameters: in_topic, out_topic, msg_type (image | pointcloud2 | imu |
navsatfix), target (the FaultEvent target this relay carries), events ('target|kind|t_start|duration' strings),
blind_fill (byte value of a blinded image, 0 or 255).
"""

import copy

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, NavSatFix, PointCloud2

from hybrid_av.sim.faults import parse_event, relay_decision
from hybrid_av_nodes import convert as C

TYPES = {"image": Image, "pointcloud2": PointCloud2, "imu": Imu, "navsatfix": NavSatFix}


class FaultRelayNode(Node):
    def __init__(self) -> None:
        super().__init__("fault_relay_node")
        p = self.declare_parameter
        cls = TYPES[p("msg_type", "image").value]
        self.target, self.fill = p("target", "camera").value, int(p("blind_fill", 0).value)
        self.events = tuple(parse_event(s) for s in p("events", [""]).value if s)
        self.last = None  # last message that passed unmodified: what a frozen sensor keeps repeating
        self.pub = self.create_publisher(cls, p("out_topic", "").value, qos_profile_sensor_data)
        self.create_subscription(cls, p("in_topic", "").value, self._on_msg, qos_profile_sensor_data)

    def _on_msg(self, m) -> None:
        mode = relay_decision(self.events, self.target, C.stamp_to_sec(m.header.stamp))
        if mode == "drop":
            return
        if mode == "freeze" and self.last is not None:
            out = copy.copy(self.last)  # same content, fresh stamp: the sensor looks alive but stuck
            out.header = m.header
            self.pub.publish(out)
            return
        if mode == "blind" and hasattr(m, "data"):
            m = copy.copy(m)
            m.data = bytes([self.fill]) * len(m.data)
        if mode == "pass":
            self.last = m
        self.pub.publish(m)


def main() -> None:
    rclpy.init()
    node = FaultRelayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
