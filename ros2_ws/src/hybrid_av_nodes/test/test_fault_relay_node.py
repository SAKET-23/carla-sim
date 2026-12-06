"""fault_relay_node: drop during the window, pass outside it (ROS dev container only)."""

import os
import signal
import subprocess
import time

import pytest
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

pytestmark = pytest.mark.ros


def test_fault_relay_node_dropout_kind():
    rclpy.init()
    proc = subprocess.Popen(
        ["ros2", "run", "hybrid_av_nodes", "fault_relay_node", "--ros-args", "-p", "in_topic:=/test/imu_in",
         "-p", "out_topic:=/test/imu_out", "-p", "msg_type:=imu", "-p", "target:=imu",
         "-p", "events:=['imu|dropout|1.0|1.0']"],
        start_new_session=True,  # `ros2 run` forks the node: kill the whole group or it leaks
    )  # fmt: skip
    n = rclpy.create_node("relay_probe")
    pub, got = n.create_publisher(Imu, "/test/imu_in", qos_profile_sensor_data), []
    n.create_subscription(
        Imu, "/test/imu_out", lambda m: got.append(m.header.stamp.sec), qos_profile_sensor_data
    )
    try:
        time.sleep(3)  # let the relay start and match
        for k in range(30):  # stamps 0.0 .. 2.9 s, one per 0.1 s
            m = Imu()
            m.header.stamp.sec, m.header.stamp.nanosec = k // 10, (k % 10) * 100_000_000
            pub.publish(m)
            end = time.monotonic() + 0.05
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.01)
        assert (
            got.count(1) == 0 and got.count(0) == 10 and got.count(2) == 10
        )  # [1.0, 2.0) dropped, rest passed
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(10)
        n.destroy_node()
        rclpy.shutdown()
