"""A13: the AEB reads the object topic of the stack mode (ground_truth: /carla/ground_truth/objects, perception:
/perception/tracks3d) and fires on a stopped car ahead (ROS dev container only)."""

import contextlib
import os
import signal
import subprocess
import time

import pytest
import rclpy
from hybrid_av_msgs.msg import TrackArray
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

pytestmark = pytest.mark.ros
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=100)
WALL_S = 100


# safety is passed quoted: a bare on is a YAML bool
def _run(mode, relay_objects=True):
    """Stopped-car scenario, constant policy: True iff /safety/aeb went high within WALL_S. In perception mode the test
    relays the simulator's ego and objects to /localization/ego_state and /perception/tracks3d (LiteSim has no sensors)."""
    ros = lambda *a: ["ros2", "run", "hybrid_av_nodes", *a, "--ros-args"]
    sim_time = ["-p", "use_sim_time:=true"]
    procs = [
        subprocess.Popen(
            [*ros("policy_node"), *sim_time, "-p", "policy:=constant"], start_new_session=True
        ),
        subprocess.Popen(
            [*ros("mpc_node"), *sim_time, "-p", f"mode:={mode}", "-p", "safety:='on'", "-p", "peer_wait_s:=30.0"],
            start_new_session=True,
        ),
        subprocess.Popen(
            [*ros("litesim_node"), "-p", "scenario:=stopped_vehicle", "-p", "seed:=0", "-p", "max_ticks:=900",
             "-p", "strict_peers:=true"],
            start_new_session=True,
        ),
    ]  # fmt: skip
    rclpy.init()
    n = rclpy.create_node("aeb_probe")
    fired = []
    n.create_subscription(Bool, "/safety/aeb", lambda m: fired.append(m.data), RELIABLE)
    if mode == "perception":
        ego_pub = n.create_publisher(Odometry, "/localization/ego_state", RELIABLE)
        trk_pub = n.create_publisher(TrackArray, "/perception/tracks3d", RELIABLE)
        n.create_subscription(Odometry, "/carla/ego/ground_truth/odom", ego_pub.publish, RELIABLE)
        if relay_objects:
            n.create_subscription(TrackArray, "/carla/ground_truth/objects", trk_pub.publish, RELIABLE)
        else:  # a track array with no tracks keeps the input synchronised
            n.create_subscription(
                TrackArray, "/carla/ground_truth/objects",
                lambda m: trk_pub.publish(TrackArray(header=m.header)), RELIABLE,
            )  # fmt: skip
    try:
        end = time.monotonic() + WALL_S
        while time.monotonic() < end and not any(fired) and all(p.poll() is None for p in procs):
            rclpy.spin_once(n, timeout_sec=0.05)
        return any(fired)
    finally:
        n.destroy_node()
        rclpy.shutdown()
        for p in procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)  # `ros2 run` forks the node: kill the whole group
            p.wait()


def test_aeb_fires_on_stopped_car_ground_truth_mode():
    assert _run("ground_truth")


def test_aeb_fires_on_stopped_car_perception_mode():
    assert _run("perception")


def test_aeb_perception_mode_reads_tracks_not_ground_truth():
    assert not _run("perception", relay_objects=False)  # empty /perception/tracks3d: nothing to brake for
