"""watchdog_node: aggregates /safety/health into per-node OK/DEGRADED/DEAD rows; never commands the vehicle."""

import math
from pathlib import Path

import numpy as np
import rclpy
import yaml
from hybrid_av_msgs.msg import NodeHealth
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image

from hybrid_av.safety.sensor_checks import image_hash
from hybrid_av.safety.watchdog import load_specs
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import _repo_path
from hybrid_av_nodes.watchdog_core import WatchdogCore


class WatchdogNode(Node):
    def __init__(self) -> None:
        super().__init__("watchdog_node")
        p = self.declare_parameter
        config, dt = p("config", "").value, float(p("dt", 0.05).value)
        config = config or _repo_path("configs/safety/watchdog.yaml")
        watch = {
            n for n in p("watch", "").value.split(",") if n
        }  # launch: the nodes it started; empty: all rows
        specs = [s for s in load_specs(config) if not watch or s.node in watch]
        sensors = (
            yaml.safe_load(Path(config).read_text()).get("sensors") if p("sensors", True).value else None
        )
        self.core = WatchdogCore(specs, dt, sensors)  # sensors:=false: a launch without sensors (LiteSim)
        self.speed = 0.0
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        self.pub = self.create_publisher(NodeHealth, "/safety/health", reliable(50))
        self.create_subscription(NodeHealth, "/safety/health", self._on_health, reliable(500))
        self.create_subscription(Clock, "/clock", self._on_clock, reliable(10))
        self.create_subscription(Odometry, "/localization/ego_state", self._on_ego, reliable(10))
        self.create_subscription(
            Image,
            p("camera_topic", "/carla/ego/camera/front/image").value,
            self._on_image,
            qos_profile_sensor_data,
        )

    def _on_health(self, m) -> None:
        self.core.on_report(m.node, C.stamp_to_sec(m.header.stamp), m.compute_ms, m.deadline_misses)

    def _on_ego(self, m) -> None:
        self.speed = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

    def _on_image(self, m) -> None:
        img = np.frombuffer(m.data, np.uint8).reshape(
            m.height, m.step
        )  # rows of m.step bytes: no channel split needed
        self.core.on_frame("camera", image_hash(img), self.speed)

    def _on_clock(self, m) -> None:
        self.core.on_clock(C.stamp_to_sec(m.clock))
        rows = [
            f"{n}:{s}" for n, s in self.core.states().items()
        ]  # one row per node per tick: "<node>:<STATE>"
        rows += [f"{n}:stale" for n in sorted(self.core.stale)] + [
            f"{n}:frozen" for n in sorted(self.core.frozen)
        ]
        for row in rows:
            out = NodeHealth()
            out.header.stamp = m.clock
            out.node, out.period_ms, out.compute_ms, out.deadline_misses = row, math.nan, 0.0, 0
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
