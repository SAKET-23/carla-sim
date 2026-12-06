"""planner_node against a synthetic ego and context (ROS dev container only)."""

import math
import os
import signal
import subprocess
import time

import pytest
import rclpy
from hybrid_av_msgs.msg import LanePlan, LocalTrajectory, Maneuver, TrackArray, TrafficContext
from hybrid_av_msgs.srv import SetGoal
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from hybrid_av.planning.lane_graph import LaneGraph

pytestmark = pytest.mark.ros
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=100)
LATCHED = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1
)


@pytest.fixture
def rig(tmp_path):
    g = LaneGraph.synthetic(3, 1, 1, block_m=400.0)
    g.to_json(str(tmp_path / "g.json"))
    rclpy.init()
    proc = subprocess.Popen(
        [
            "ros2",
            "run",
            "hybrid_av_nodes",
            "planner_node",
            "--ros-args",
            "-p",
            f"lane_graph:={tmp_path / 'g.json'}",
        ],
        start_new_session=True,  # `ros2 run` forks the node: kill the whole group or it leaks into later tests
    )
    node = rclpy.create_node("planner_probe")
    c = g.segments[0].center
    r = type("Rig", (), {})()
    r.node, r.ego0, r.n = node, (float(c[3, 0]), float(c[3, 1])), 0
    r.ego = node.create_publisher(Odometry, "/carla/ego/ground_truth/odom", RELIABLE)
    r.objs = node.create_publisher(TrackArray, "/carla/ground_truth/objects", RELIABLE)
    r.ctx = node.create_publisher(TrafficContext, "/carla/ego/traffic_context", RELIABLE)
    r.man, r.traj = [], []
    node.create_subscription(Maneuver, "/planning/maneuver", r.man.append, RELIABLE)
    node.create_subscription(LocalTrajectory, "/planning/local_trajectory", r.traj.append, RELIABLE)
    r.cli = node.create_client(SetGoal, "/planning/set_goal")

    def feed(ticks):  # 20 Hz ego and context
        for _ in range(ticks):
            t = r.n * 0.05
            o, k = Odometry(), TrafficContext()
            o.header.stamp = k.header.stamp = rclpy.time.Time(seconds=t).to_msg()
            o.pose.pose.position.x, o.pose.pose.position.y = r.ego0
            o.pose.pose.orientation.w = 1.0
            o.twist.twist.linear.x = 8.0
            k.dist_to_stop_line = k.dist_to_stop_sign = k.dist_to_junction = math.inf
            k.speed_limit, k.lane_width = 13.89, 3.5
            r.ctx.publish(k)
            r.ego.publish(o)
            r.n += 1
            end = time.monotonic() + 0.05
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.005)

    def call(x, y, warm=True):
        for _ in range(100):  # the node needs a moment to start
            if warm:
                feed(1)
            else:
                rclpy.spin_once(node, timeout_sec=0.05)
            if r.cli.service_is_ready():
                break
        if warm:
            feed(10)  # service discovery precedes topic discovery: let the node receive ego and context
        q = SetGoal.Request()
        q.goal.x, q.goal.y = x, y
        f = r.cli.call_async(q)
        rclpy.spin_until_future_complete(node, f, timeout_sec=5.0)
        return f.result()

    r.feed, r.call = feed, call
    yield r
    os.killpg(proc.pid, signal.SIGINT)
    proc.wait(10)
    node.destroy_node()
    rclpy.shutdown()


def test_set_goal_returns_route_length_and_publishes_lane_plan_transient_local(rig):
    res = rig.call(rig.ego0[0] + 150.0, rig.ego0[1])
    assert res.success and res.route_length > 100.0
    late = []
    rig.node.create_subscription(LanePlan, "/planning/lane_plan", late.append, LATCHED)
    rig.feed(10)
    assert late and list(late[0].segment_ids)


def test_set_goal_unreachable_returns_false(rig):
    # no ego state yet, so there is no start to route from (the unreachable-goal case itself: test_planner_core)
    res = rig.call(rig.ego0[0] + 150.0, rig.ego0[1], warm=False)
    assert res is not None and res.success is False


def test_maneuver_topic_rate_and_fields(rig):
    rig.call(rig.ego0[0] + 150.0, rig.ego0[1])
    rig.man.clear()
    rig.traj.clear()
    rig.feed(60)  # 3 s of 20 Hz ticks; rate over sim time (the wall-clock feed loop overshoots 5 ms per tick)
    assert len(rig.man) / 3.0 == pytest.approx(10.0, rel=0.05)
    assert math.isnan(rig.man[-1].s_stop) and rig.man[-1].state
    assert len(rig.traj[-1].x) == 41
