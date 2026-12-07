"""WatchdogCore stale/frozen extension (host) and the node-level fault chain (ROS dev container only)."""

import os
import signal
import subprocess
import time

import pytest
from hybrid_av_nodes.watchdog_core import WatchdogCore

from hybrid_av.safety.watchdog import NodeSpec

DT = 0.05
SPEC = NodeSpec("n", "/t", 1, 10.0, True)


def core():
    return WatchdogCore([SPEC], DT, {"camera": 1})


def tick(c, k, beat=True):
    c.on_clock(k * DT)
    if beat:
        c.on_report("camera", k * DT, 0.0, 0)
        c.on_report("n", k * DT, 1.0, 0)


def test_stale_sensor_reported_after_four_silent_ticks():
    c = core()
    for k in range(10):
        tick(c, k)
    assert c.stale == frozenset()
    for k in range(10, 17):
        tick(c, k, beat=False)
    assert c.stale == {"camera"}
    tick(c, 17)
    tick(c, 18)
    assert c.stale == frozenset()


def test_frozen_flag_set_and_cleared_with_speed_gate():
    c = core()
    for _ in range(3):
        c.on_frame("camera", b"x", 5.0)
    assert c.frozen == {"camera"}
    c.on_frame("camera", b"y", 5.0)
    assert c.frozen == set()
    for _ in range(100):
        c.on_frame("camera", b"x", 0.0)
    assert c.frozen == set()


@pytest.mark.ros
def test_watchdog_reports_stale_and_frozen():
    import rclpy
    from hybrid_av_msgs.msg import NodeHealth
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image

    rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
    rclpy.init()
    procs = [
        subprocess.Popen(["ros2", "run", "hybrid_av_nodes", "watchdog_node"], start_new_session=True),
        subprocess.Popen(
            ["ros2", "run", "hybrid_av_nodes", "fault_relay_node", "--ros-args", "-p", "in_topic:=/test/camera",
             "-p", "out_topic:=/carla/ego/camera/front/image", "-p", "target:=camera", "-p",
             "events:=['camera|frozen|1.0|inf']"],
            start_new_session=True,
        ),
    ]  # fmt: skip
    n = rclpy.create_node("faults_probe")
    clock, ego = (
        n.create_publisher(Clock, "/clock", rel),
        n.create_publisher(Odometry, "/localization/ego_state", rel),
    )
    cam, rows = n.create_publisher(Image, "/test/camera", qos_profile_sensor_data), []
    n.create_subscription(NodeHealth, "/safety/health", lambda m: rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.node)), rel)  # fmt: skip
    try:
        ready = time.monotonic() + 60.0  # busy runners start the nodes late: publish only once they listen
        while time.monotonic() < ready and not (
            cam.get_subscription_count() > 0 and clock.get_subscription_count() > 0
        ):
            rclpy.spin_once(n, timeout_sec=0.05)
        for k in range(120):  # 6 s of sim time; the camera starts repeating its last frame at 1.0 s
            t = k * DT
            c = Clock()
            c.clock.sec, c.clock.nanosec = int(t), round((t % 1) * 1e9)
            o = Odometry()
            o.header.stamp = c.clock
            o.twist.twist.linear.x = 5.0
            im = Image()
            im.header.stamp, im.height, im.width, im.step, im.encoding = c.clock, 32, 32, 96, "rgb8"
            im.data = bytes([k % 256]) * (32 * 96)  # a different frame every tick
            clock.publish(c)
            ego.publish(o)
            cam.publish(im)
            end = time.monotonic() + DT
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.005)
        first = [t for t, name in rows if name == "camera:frozen"]
        assert first and first[0] - 1.0 <= 0.4
    finally:
        for p in procs:
            os.killpg(p.pid, signal.SIGINT)  # ros2 run forks the node: signal the group
            p.wait(10)
        n.destroy_node()
        rclpy.shutdown()


@pytest.mark.ros
def test_supervisor_cause_names_killed_node():
    import rclpy
    from hybrid_av_msgs.msg import NodeHealth, SupervisorState
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock

    rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=500)
    rclpy.init()
    procs = [
        subprocess.Popen(["ros2", "run", "hybrid_av_nodes", "watchdog_node"], start_new_session=True),
        subprocess.Popen(["ros2", "run", "hybrid_av_nodes", "supervisor_node"], start_new_session=True),
    ]
    n = rclpy.create_node("kill_probe")
    clock, ego = (
        n.create_publisher(Clock, "/clock", rel),
        n.create_publisher(Odometry, "/localization/ego_state", rel),
    )
    health, sup = n.create_publisher(NodeHealth, "/safety/health", rel), []
    n.create_subscription(SupervisorState, "/safety/supervisor", lambda m: sup.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.cause)), rel)  # fmt: skip
    nodes = ("localization_node", "mpc_node", "planner_node", "detection_node", "tracker_node")
    try:
        for k in range(300):  # the stand-in planner_node stops publishing at 8.0 s sim time
            t = k * DT
            c = Clock()
            c.clock.sec, c.clock.nanosec = int(t), round((t % 1) * 1e9)
            o = Odometry()
            o.header.stamp = c.clock
            o.twist.twist.linear.x = 10.0
            clock.publish(c)
            ego.publish(o)
            for name in nodes:
                if name == "planner_node" and t >= 8.0:
                    continue
                h = NodeHealth()
                h.header.stamp, h.node = c.clock, name
                health.publish(h)
            end = time.monotonic() + DT
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.005)
        hit = [t for t, cause in sup if "planner_dead" in cause]
        assert hit and hit[0] - 8.0 <= 0.5
    finally:
        for p in procs:
            os.killpg(p.pid, signal.SIGINT)  # ros2 run forks the node: signal the group
            p.wait(10)
        n.destroy_node()
        rclpy.shutdown()
