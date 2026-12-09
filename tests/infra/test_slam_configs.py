"""X4 A6-A8: container runners are registered, fail soft, and GPL SLAM programs stay out of our package."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
CONTAINER_METHODS = ["slam_toolbox", "fast_lio2", "lio_sam", "rtabmap_stereo", "rtabmap_lidar"]


def _load(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("method", CONTAINER_METHODS)
def test_container_methods_registered_and_fail_soft(method, tmp_path):
    sb = _load("scripts/slam_benchmark.py")
    assert method in sb.METHODS
    gt = tmp_path / "gt.tum"
    np.savetxt(gt, [[0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 0, 0, 1]])
    out = tmp_path / "out"
    assert (
        sb.main(["--method", method, "--bag", str(tmp_path / "no_bag"), "--gt", str(gt), "--out", str(out)])
        == 0
    )
    m = json.loads((out / "metrics.json").read_text())
    assert m["status"] == "failed" and m["failure_reason"]


def test_rebase_to_first_pose_and_camera_to_lidar():
    rb = _load("infra/slam/rebase_tum.py")
    P0 = np.r_[[5.0, 1, 0], R.from_euler("z", 0.5).as_quat()]
    P1 = np.r_[[6.0, 1, 0], R.from_euler("z", 0.5).as_quat()]
    out = rb.rebase(np.array([[0, *P0], [1, *P1]]))
    assert np.allclose(out[0, 1:], [0, 0, 0, 0, 0, 0, 1], atol=1e-9)
    assert np.allclose(
        out[1, 1:4], [np.cos(0.5), -np.sin(0.5), 0], atol=1e-9
    )  # world +x seen in the first pose's frame
    tr = np.eye(4)
    tr[:3, :3] = R.from_euler("x", np.pi / 2).as_matrix()  # lidar -> camera axes
    out = rb.rebase(np.array([[0, 0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 2.0, 0, 0, 0, 1]]), tr)
    assert np.allclose(out[1, 1:4], np.linalg.inv(tr[:3, :3]) @ [0, 0, 2.0])


def test_no_gpl_import():
    pat = re.compile(
        r"^\s*(?:import|from)\s+(fast_lio\w*|genz_lio\w*|lio_sam\w*|orbslam\w*|slam_toolbox\w*|rtabmap\w*)",
        re.MULTILINE,
    )
    for d in ("src", "scripts"):
        for f in (ROOT / d).rglob("*.py"):
            assert not pat.search(f.read_text()), f


def test_extrinsic_from_rig_and_fast_lio_config(tmp_path):
    mk = _load("infra/slam/make_lio_config.py")
    cfg = mk.make("fast_lio2", rig=ROOT / "configs/sensors/slam_capture.yaml")
    p = cfg["/**"]["ros__parameters"]
    assert p["mapping"]["extrinsic_T"] == pytest.approx([0, 0, 1.4])  # lidar z 1.9 minus imu z 0.5
    assert p["mapping"]["extrinsic_R"] == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert (
        p["preprocess"]["timestamp_unit"] == 0
    )  # seconds; FAST_LIO_ROS2 preprocess.cpp: SEC scales to its ms curvature


def test_kitti_imu_calib_gives_minus_t(tmp_path):
    mk = _load("infra/slam/make_lio_config.py")
    f = tmp_path / "c.txt"
    f.write_text("calib_time: x\nR: 1 0 0 0 1 0 0 0 1\nT: -0.8 0.3 -0.8\n")
    p = mk.make("fast_lio2", kitti_imu_calib=f)["/**"]["ros__parameters"]
    assert p["mapping"]["extrinsic_T"] == pytest.approx([0.8, -0.3, 0.8])
    assert p["preprocess"]["scan_rate"] == 10 and p["preprocess"]["scan_line"] == 64


def test_rebase_ply_keeps_extra_properties(tmp_path):
    rb = _load("infra/slam/rebase_tum.py")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "u1", 3)])
    v = np.zeros(2, dt)
    v["x"], v["rgb"] = [5.0, 6.0], [[1, 2, 3], [4, 5, 6]]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
    hdr += "property uchar r\nproperty uchar g\nproperty uchar b\nend_header\n"
    (tmp_path / "a.ply").write_bytes(hdr.encode() + v.tobytes())
    tum = np.array([[0, 5.0, 0, 0, 0, 0, 0, 1]])
    rb.rebase_ply(str(tmp_path / "a.ply"), str(tmp_path / "b.ply"), tum)
    raw = (tmp_path / "b.ply").read_bytes()
    out = np.frombuffer(
        raw[raw.index(b"end_header\n") + 11 :],
        np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("c", "u1", 3)]),
    )
    assert out["x"].tolist() == [0.0, 1.0] and out["c"].tolist() == [[1, 2, 3], [4, 5, 6]]


def test_lio_sam_config_time_and_extrinsic(tmp_path):
    mk = _load("infra/slam/make_lio_config.py")
    p = mk.make("lio_sam", rig=ROOT / "configs/sensors/slam_capture.yaml")["/**"]["ros__parameters"]
    assert p["extrinsicTrans"] == pytest.approx(
        [0, 0, -1.4]
    )  # IMU origin as seen from the lidar frame (opposite sign of FAST-LIO's)
    assert p["sensor"] == "velodyne" and p["N_SCAN"] == 64
    assert (
        "seconds" in mk.LIO_SAM_TIME_UNIT
    )  # imageProjection.cpp: points.back().time added to the scan stamp


def test_rebase_anchor_starts_at_ground_truth_pose():
    rb = _load("infra/slam/rebase_tum.py")
    est = np.array([[3.0, 5.0, 0, 0, 0, 0, 0, 1], [3.1, 6.0, 0, 0, 0, 0, 0, 1]])
    gt = np.r_[3.0, [2.0, 1.0, 0], R.from_euler("z", 0.3).as_quat()]
    out = rb.rebase(est, anchor=gt)
    assert np.allclose(out[0, 1:], gt[1:], atol=1e-9)
    assert np.allclose(np.linalg.norm(out[1, 1:4] - out[0, 1:4]), 1.0)  # motion length kept
