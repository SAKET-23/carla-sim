import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/kitti_to_bag.py"
TR = np.array([[0, -1, 0, 0.1], [0, 0, -1, -0.2], [1, 0, 0, -0.3], [0, 0, 0, 1.0]])


def _load():
    spec = importlib.util.spec_from_file_location("kitti_to_bag", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _poses(n):
    out = []
    for k in range(n):
        T = np.eye(4)
        a = 0.05 * k
        T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        T[:3, 3] = [0.3 * k, 0.01 * k, 1.0 * k]
        out.append(T)
    return out


def make_kitti_fixture(tmp_path, n_scans=5, n_points=200, Tr=TR, poses=None):
    """Tiny KITTI-format tree; returns (kitti_dir, scans)."""
    rng = np.random.default_rng(0)
    seq = tmp_path / "sequences/00"
    (seq / "velodyne").mkdir(parents=True)
    (tmp_path / "poses").mkdir()
    scans = []
    for k in range(n_scans):
        pts = rng.uniform(-20, 20, (n_points, 4)).astype(np.float32)
        pts[:, 2] = rng.uniform(-2, 1, n_points)
        pts.tofile(seq / "velodyne" / f"{k:06d}.bin")
        scans.append(pts)
    (seq / "times.txt").write_text("\n".join(f"{0.1 * k:.6e}" for k in range(n_scans)) + "\n")
    if Tr is not None:
        (seq / "calib.txt").write_text(
            "P0: " + " ".join(["0"] * 12) + "\nTr: " + " ".join(map(str, Tr[:3].ravel())) + "\n"
        )
    poses = _poses(n_scans) if poses is None else poses
    (tmp_path / "poses/00.txt").write_text(
        "\n".join(" ".join(f"{v:.12e}" for v in T[:3].ravel()) for T in poses) + "\n"
    )
    return tmp_path, scans


def _read(bag, topic):
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(bag) as rd:
        return [
            ts.deserialize_cdr(raw, c.msgtype)
            for c, _, raw in rd.messages(connections=[c for c in rd.connections if c.topic == topic])
        ]


def _cloud(msg):
    names = [f.name for f in msg.fields]
    fmts = {7: "<f4", 4: "<u2"}
    dt = np.dtype(
        {
            "names": names,
            "formats": [fmts[f.datatype] for f in msg.fields],
            "offsets": [f.offset for f in msg.fields],
            "itemsize": msg.point_step,
        }
    )
    return np.frombuffer(bytes(msg.data), dtype=dt)


def test_bag_roundtrip_point_count(tmp_path):
    kd, scans = make_kitti_fixture(tmp_path / "k")
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag)
    clouds = _read(bag, "/kitti/velo/pointcloud")
    assert len(clouds) == 5
    c = _cloud(clouds[0])
    assert len(c) == len(scans[0])
    for i, n in enumerate(["x", "y", "z", "intensity"]):
        np.testing.assert_array_equal(c[n], scans[0][:, i])


def test_poses_match_ground_truth_file(tmp_path):
    kd, _ = make_kitti_fixture(tmp_path / "k")
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag)
    rows = (kd / "poses/00.txt").read_text().strip().splitlines()
    assert len(_read(bag, "/kitti/gtruth/odom")) == len(rows)
    assert len(_read(bag, "/tf_static")) == 1


def test_poses_converted_to_lidar_frame(tmp_path):
    mod = _load()
    cam = _poses(5)
    got = mod.lidar_poses(TR, np.stack(cam))
    for g, T in zip(got, cam, strict=True):
        np.testing.assert_allclose(g, np.linalg.inv(TR) @ T @ TR, atol=1e-9)
    kd, _ = make_kitti_fixture(tmp_path / "k")
    bag = tmp_path / "bag"
    mod.kitti_to_bag(kd, "00", bag)
    odom = _read(bag, "/kitti/gtruth/odom")[3]
    p = odom.pose.pose.position
    np.testing.assert_allclose([p.x, p.y, p.z], got[3][:3, 3], atol=1e-9)


def test_kitti_pose_count_mismatch_raises(tmp_path):
    kd, _ = make_kitti_fixture(tmp_path / "k", poses=_poses(4))
    with pytest.raises(ValueError, match="poses"):
        _load().kitti_to_bag(kd, "00", tmp_path / "bag")


def test_missing_calib_raises(tmp_path):
    kd, _ = make_kitti_fixture(tmp_path / "k", Tr=None)
    with pytest.raises(FileNotFoundError):
        _load().kitti_to_bag(kd, "00", tmp_path / "bag")


def test_synth_time_monotonic_within_sweep(tmp_path):
    kd, _ = make_kitti_fixture(tmp_path / "k", n_points=500)
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag, synth_time=True)
    c = _cloud(_read(bag, "/kitti/velo/pointcloud")[0])
    assert c["time"].min() >= 0 and c["time"].max() < 0.1
    assert c["ring"].max() <= 63
    az = np.mod(np.arctan2(c["y"], c["x"]), 2 * np.pi)
    assert np.all(np.diff(c["time"][np.argsort(az, kind="stable")]) >= 0)


def test_synth_ring_zero_is_top_beam(tmp_path):
    kd, _ = make_kitti_fixture(tmp_path / "k", n_points=500)
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag, synth_time=True)
    c = _cloud(_read(bag, "/kitti/velo/pointcloud")[0])
    elev = np.arctan2(c["z"], np.hypot(c["x"], c["y"]))
    assert c["ring"][np.argmax(elev)] == 0  # CARLA convention: ring 0 is the top laser
    assert c["ring"][np.argmin(elev)] == 63


def test_tf_static_is_transient_local(tmp_path):
    from rosbags.interfaces import QosDurability
    from rosbags.rosbag2 import Reader

    kd, _ = make_kitti_fixture(tmp_path / "k")
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag)
    with Reader(bag) as rd:
        (conn,) = [c for c in rd.connections if c.topic == "/tf_static"]
    assert conn.ext.offered_qos_profiles[0].durability == QosDurability.TRANSIENT_LOCAL


def test_cli_help_mentions_synthetic_time():
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], check=False, capture_output=True, text=True)
    assert out.returncode == 0
    assert "synthetic" in out.stdout.lower()
    assert "counter-clockwise" in out.stdout


@pytest.mark.ros
def test_bag_readable_by_ros2bag(tmp_path):
    if shutil.which("ros2") is None:
        pytest.skip("ros2 CLI not available (run in the ROS dev container)")
    kd, _ = make_kitti_fixture(tmp_path / "k")
    bag = tmp_path / "bag"
    _load().kitti_to_bag(kd, "00", bag, synth_time=True)
    out = subprocess.run(["ros2", "bag", "info", str(bag)], check=False, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "/kitti/velo/pointcloud" in out.stdout and "Count: 5" in out.stdout
    # a late transient_local subscriber (tf2's static listener) must get the transform during play
    sub = (
        "import rclpy;from rclpy.node import Node;from rclpy.qos import *;from tf2_msgs.msg import TFMessage;"
        "rclpy.init();n=Node('s');g=[];q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,"
        "reliability=ReliabilityPolicy.RELIABLE);n.create_subscription(TFMessage,'/tf_static',g.append,q);"
        "import time;t=time.time()\nwhile not g and time.time()-t<15: rclpy.spin_once(n,timeout_sec=0.1)\n"
        "print('GOT' if g else 'NONE')"
    )
    play = subprocess.Popen(
        ["ros2", "bag", "play", "--loop", str(bag)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        time.sleep(1.0)
        got = subprocess.run(["python3", "-c", sub], check=False, capture_output=True, text=True, timeout=60)
    finally:
        play.kill()
        play.wait()
    assert "GOT" in got.stdout, got.stdout + got.stderr
