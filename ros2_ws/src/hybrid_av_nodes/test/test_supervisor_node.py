"""supervisor_node against a synthetic clock, ego and health stream (ROS dev container only).
Each test starts its own node process so the state machine starts from NOMINAL."""

import itertools
import os
import signal
import subprocess
import time

import pytest
import rclpy
from hybrid_av_msgs.msg import NodeHealth, OddStatus, SupervisorState
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

pytestmark = pytest.mark.ros
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
DT = 0.05


class Harness:
    def __init__(self, mode):
        self.proc = subprocess.Popen(
            ["ros2", "run", "hybrid_av_nodes", "supervisor_node", "--ros-args", "-p", f"mode:={mode}"],
            start_new_session=True,  # `ros2 run` forks the node: kill the whole group or it leaks
        )
        self.node = rclpy.create_node("supervisor_probe")
        n = self.node
        self.clock = n.create_publisher(Clock, "/clock", RELIABLE)
        self.ego = n.create_publisher(Odometry, "/localization/ego_state", RELIABLE)
        self.health = n.create_publisher(NodeHealth, "/safety/health", RELIABLE)
        self.sup, self.odd, self.tor, self.tick = [], [], [], 0
        n.create_subscription(SupervisorState, "/safety/supervisor", self.sup.append, RELIABLE)
        n.create_subscription(OddStatus, "/safety/odd", self.odd.append, RELIABLE)
        n.create_subscription(Bool, "/safety/tor", self.tor.append, RELIABLE)

    def close(self):
        os.killpg(self.proc.pid, signal.SIGINT)
        self.proc.wait(10)
        self.node.destroy_node()

    def feed(self, ticks, beat=(), rows=()):
        """One synthetic tick per 50 ms of wall time; `beat` are plain heartbeats, `rows` watchdog rows."""
        for _ in range(ticks):
            t = self.tick * DT
            c = Clock()
            c.clock.sec, c.clock.nanosec = int(t), round((t % 1) * 1e9)
            o = Odometry()
            o.header.stamp = c.clock
            o.twist.twist.linear.x = 10.0
            self.clock.publish(c)
            self.ego.publish(o)
            for name in (*beat, *rows):
                h = NodeHealth()
                h.header.stamp, h.node = c.clock, name
                self.health.publish(h)
            self.tick += 1
            end = time.monotonic() + DT
            while time.monotonic() < end:
                rclpy.spin_once(self.node, timeout_sec=0.005)

    def warm_up(self):
        for _ in range(100):  # the node needs a moment to start and match
            self.feed(1, beat=("camera",))
            if self.sup:
                return
        raise AssertionError("supervisor_node never published")


@pytest.fixture
def make():
    rclpy.init()
    made = []

    def _make(mode):
        made.append(Harness(mode))
        return made[-1]

    yield _make
    for h in made:
        h.close()
    rclpy.shutdown()


def test_supervisor_node_publishes_10hz(make):
    h = make("l3")
    h.warm_up()
    for q in (h.sup, h.odd, h.tor):
        q.clear()
    h.feed(60, beat=("camera",))  # 3 s
    for q in (h.sup, h.odd, h.tor):
        assert 9 <= len(q) / 3.0 <= 11


def test_supervisor_node_planner_dead_mrm_immediate(make):
    h = make("l3")
    h.warm_up()
    h.feed(20, beat=("camera",), rows=("planner_node:DEAD",))
    assert h.sup[-1].state == "MRM_IMMEDIATE" and "planner_dead" in h.sup[-1].cause


def test_supervisor_node_tor_on_camera_lost_l3(make):
    h = make("l3")
    h.warm_up()
    h.feed(20, beat=("camera",))
    h.feed(120)  # the camera heartbeat stops
    tor = [m for m in h.sup if m.state == "TOR"]
    assert tor and any(t.data for t in h.tor)
    assert all(m.state != "MRM" for m in h.sup)
    steps = [round(a.tor_remaining - b.tor_remaining, 3) for a, b in itertools.pairwise(tor)]
    assert steps and set(steps) == {0.1}
