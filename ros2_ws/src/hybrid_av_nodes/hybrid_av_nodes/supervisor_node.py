"""supervisor_node: ODD monitor and L3/L4 supervisor at 10 Hz on the sim clock; never commands the vehicle."""

import math
from pathlib import Path

import rclpy
import yaml
from hybrid_av_msgs.msg import FeatureVector, NodeHealth, OddStatus, SupervisorState, TrafficContext
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import _repo_path
from hybrid_av_nodes.supervisor_core import SupervisorCore


class SupervisorNode(Node):
    def __init__(self) -> None:
        super().__init__("supervisor_node")
        p = self.declare_parameter
        mode = p("mode", "l3").value
        if mode not in ("l3", "l4"):
            raise ValueError(f"mode must be l3 or l4, got {mode!r}")
        load = lambda given, rel: yaml.safe_load(Path(given or _repo_path(rel)).read_text())
        sup_cfg = load(p("config", "").value, "configs/safety/supervisor.yaml")
        odd_cfg = load(p("odd_config", "").value, "configs/safety/odd.yaml")
        tor_s, reaction = float(p("tor_s", math.nan).value), float(p("driver_reaction_s", -1.0).value)
        self.core = SupervisorCore(
            mode, sup_cfg, odd_cfg, None if math.isnan(tor_s) else tor_s, float(p("dt", 0.05).value),
            None if reaction < 0 else reaction,
        )  # fmt: skip
        self.mode, self.unwrap = mode, C.HeadingUnwrapper()
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        self.odd_pub = self.create_publisher(OddStatus, "/safety/odd", reliable(10))
        self.sup_pub = self.create_publisher(SupervisorState, "/safety/supervisor", reliable(10))
        self.tor_pub = self.create_publisher(Bool, "/safety/tor", reliable(10))
        self.create_subscription(NodeHealth, "/safety/health", self._on_health, reliable(500))
        self.create_subscription(Odometry, "/localization/ego_state", self._on_ego, reliable(10))
        self.create_subscription(FeatureVector, "/autonomy/features", self._on_features, reliable(10))
        self.create_subscription(TrafficContext, "/carla/ego/traffic_context", self._on_context, reliable(10))
        self.create_subscription(Clock, "/clock", self._on_clock, reliable(10))

    def _on_health(self, m) -> None:
        self.core.on_health(m.node, C.stamp_to_sec(m.header.stamp), m.deadline_misses)

    def _on_ego(self, m) -> None:
        self.core.on_ego(C.ego_from_odometry(m, self.unwrap), math.sqrt(max(m.pose.covariance[0], 0.0)))

    def _on_features(self, m) -> None:
        self.core.on_context(mu_est=m.mu_est)

    def _on_context(self, m) -> None:
        self.core.on_context(speed_limit=m.speed_limit)

    def _on_clock(self, m) -> None:
        step = self.core.on_clock(C.stamp_to_sec(m.clock))
        if step is None:
            return
        odd, sup = step
        o = OddStatus()
        o.header.stamp, o.inside, o.violated = m.clock, odd.inside, list(odd.violated)
        o.mu_est, o.loc_sigma = float(odd.mu_est), float(odd.loc_sigma)
        s = SupervisorState()
        s.header.stamp, s.mode, s.state, s.cause = m.clock, self.mode, sup.state, sup.cause
        s.tor_remaining, s.mrm_variant = sup.tor_remaining, sup.mrm_variant
        s.speed_scale, s.headway_scale = sup.speed_scale, sup.headway_scale
        self.odd_pub.publish(o)
        self.sup_pub.publish(s)
        self.tor_pub.publish(Bool(data=sup.state == "TOR"))


def main() -> None:
    rclpy.init()
    node = SupervisorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
