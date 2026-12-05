"""watchdog_node: aggregates /safety/health into per-node OK/DEGRADED/DEAD rows; never commands the vehicle."""

import math

import rclpy
from hybrid_av_msgs.msg import NodeHealth
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

from hybrid_av.safety.watchdog import load_specs
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import _repo_path
from hybrid_av_nodes.watchdog_core import WatchdogCore


class WatchdogNode(Node):
    def __init__(self) -> None:
        super().__init__("watchdog_node")
        p = self.declare_parameter
        config, dt = p("config", "").value, float(p("dt", 0.05).value)
        specs = load_specs(config or _repo_path("configs/safety/watchdog.yaml"))
        self.core = WatchdogCore(specs, dt)
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        self.pub = self.create_publisher(NodeHealth, "/safety/health", reliable(50))
        self.create_subscription(NodeHealth, "/safety/health", self._on_health, reliable(500))
        self.create_subscription(Clock, "/clock", self._on_clock, reliable(10))

    def _on_health(self, m) -> None:
        self.core.on_report(m.node, C.stamp_to_sec(m.header.stamp), m.compute_ms, m.deadline_misses)

    def _on_clock(self, m) -> None:
        self.core.on_clock(C.stamp_to_sec(m.clock))
        for node, state in self.core.states().items():  # one row per node per tick: "<node>:<STATE>"
            out = NodeHealth()
            out.header.stamp = m.clock
            out.node, out.period_ms, out.compute_ms, out.deadline_misses = f"{node}:{state}", math.nan, 0.0, 0
            self.pub.publish(out)


def main() -> None:
    rclpy.init()
    node = WatchdogNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
