"""CarlaBridge in capture mode: wedge lists become one LiDAR sweep, IMU samples keep their own stamps (ROS dev container)."""

from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from hybrid_av_nodes.carla_bridge import CarlaBridge
from hybrid_av_nodes.fake_sensors import FakeRigData

pytestmark = pytest.mark.ros
CAPTURE = str(Path(__file__).resolve().parents[4] / "configs" / "sensors" / "slam_capture.yaml")
WDT, N = 0.005, 10
RING_TIME = np.dtype(
    {"names": ["ring", "time"], "formats": ["<u2", "<f4"], "offsets": [16, 20], "itemsize": 24}
)


@pytest.fixture
def node():
    rclpy.init(args=["--ros-args", "-p", f"sensors:={CAPTURE}"])
    n = CarlaBridge()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def capture_data(fake, t, frame0=100, n=N):
    """What CarlaSim.last_sensor_data holds after one capture step: n wedges and n IMU samples ending at time t."""
    fr = [fake.frame(frame0 + k, t - (n - 1 - k) * WDT) for k in range(n)]
    out = dict(fr[-1])
    out["lidar"], out["lidar_semantic"] = [f["lidar"] for f in fr], [f["lidar_semantic"] for f in fr]
    out["imu"] = [f["imu"][0] for f in fr]
    return out


def publish(node, data_list):
    got = {}
    for p in node.publishers:
        p.publish = lambda m, t=p.topic_name: got.setdefault(t, []).append(m)
    for data, t in data_list:
        node._publish_sensors(data, _stamp(t), t, data["lidar"][-1].frame)  # the tick's sim frame
    return got


def _stamp(t):
    from builtin_interfaces.msg import Time

    return Time(sec=int(t), nanosec=round((t % 1) * 1e9))


def sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def test_capture_sweep_published_with_ring_time(node):
    fake = FakeRigData(CAPTURE, n_lidar_points=6400)
    data = capture_data(fake, 1.0)
    got = publish(node, [(data, 1.0)])
    (msg,) = got["/carla/ego/lidar/points"]
    assert msg.width == 6400 * N and msg.point_step == 24
    rec = np.frombuffer(bytes(msg.data), RING_TIME)
    assert rec["time"].max() == pytest.approx(0.045, abs=1e-6)
    expect = np.concatenate(
        [np.repeat(np.arange(64), [w.get_point_count(c) for c in range(64)]) for w in data["lidar"]]
    )
    assert (rec["ring"] == expect).all()
    assert sec(msg.header.stamp) == pytest.approx(1.0 - 0.045, abs=1e-6)  # the first wedge's stamp
    (sem,) = got["/carla/ego/lidar_semantic/points"]
    assert sem.width == 6400 * N


@pytest.mark.parametrize("frames", [range(9), [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]], ids=["nine", "gap"])
def test_incomplete_sweep_not_published(node, frames):
    fake = FakeRigData(CAPTURE, n_lidar_points=640)
    data = capture_data(fake, 1.0)
    data["lidar"] = data["lidar"][: len(frames)]
    for w, f in zip(data["lidar"], frames, strict=True):
        w.frame = 100 + f
    got = publish(node, [(data, 1.0)])
    assert "/carla/ego/lidar/points" not in got and node.skipped["lidar"] == 1
    assert "/carla/ego/imu" in got  # the rest of the tick still publishes


def test_imu_stamps_are_sample_timestamps_200hz(node):
    fake = FakeRigData(CAPTURE, n_lidar_points=640)
    got = publish(
        node, [(capture_data(fake, 0.05 * (k + 1), 100 + 10 * k), 0.05 * (k + 1)) for k in range(3)]
    )
    ts = np.array([sec(m.header.stamp) for m in got["/carla/ego/imu"]])
    assert len(ts) == 30 and (np.diff(ts) > 0).all()
    assert np.allclose(np.diff(ts), WDT, atol=1e-6)


def _imu_stamps(node, ticks, drop=None):
    """IMU stamps over `ticks` 0.05 s ticks; `drop` = (tick, sample index) removes one sample (a collect timeout)."""
    fake = FakeRigData(CAPTURE, n_lidar_points=64)
    seq = []
    for k in range(ticks):
        data = capture_data(fake, 0.05 * (k + 1), 100 + N * k)
        if drop and drop[0] == k:
            del data["imu"][drop[1]]
        seq.append((data, 0.05 * (k + 1)))
    return np.array([sec(m.header.stamp) for m in publish(node, seq)["/carla/ego/imu"]])


def test_imu_200_strictly_increasing_stamps_per_second(node):
    ts = _imu_stamps(node, 20)
    assert len(ts) == 200 and (np.diff(ts) > 0).all()
    assert np.allclose(np.diff(ts), WDT, atol=1e-6)


@pytest.mark.parametrize("idx", [N - 1, 4], ids=["last", "middle"])
def test_missing_imu_sample_leaves_a_gap_not_a_repeat(node, idx):
    ts = _imu_stamps(node, 3, drop=(1, idx))
    d = np.diff(ts)
    assert len(ts) == 29 and (d > 0).all()
    assert np.isclose(d, 2 * WDT, atol=1e-6).sum() == 1 and np.isclose(d, WDT, atol=1e-6).sum() == 27


def test_late_imu_sample_keeps_stamps_strictly_spaced(node):
    """A tick-1 sample delivered with tick 2 (11 samples there) still gets its own frame's stamp."""
    fake = FakeRigData(CAPTURE, n_lidar_points=64)
    seq = [(capture_data(fake, 0.05 * (k + 1), 100 + N * k), 0.05 * (k + 1)) for k in range(3)]
    seq[1][0]["imu"].insert(0, seq[0][0]["imu"].pop())
    ts = np.array([sec(m.header.stamp) for m in publish(node, seq)["/carla/ego/imu"]])
    assert len(ts) == 30 and np.allclose(np.diff(ts), WDT, atol=1e-6)  # every step 0.005: no repeat, no gap


def test_sweep_stamp_is_first_wedge_frame_time(node):
    fake = FakeRigData(CAPTURE, n_lidar_points=64)
    got = publish(node, [(capture_data(fake, 1.0), 1.0)])
    (msg,) = got["/carla/ego/lidar/points"]
    assert sec(msg.header.stamp) == pytest.approx(100 * WDT + (1.0 - 109 * WDT), abs=1e-6)
