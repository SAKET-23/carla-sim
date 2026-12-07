import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rosbags")
from rosbags.highlevel import AnyReader

_SPEC = importlib.util.spec_from_file_location(
    "convert_dataset", Path(__file__).resolve().parents[2] / "scripts/convert_dataset.py"
)
cd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cd)


def _write_pcd(path: Path, pts: np.ndarray) -> None:
    head = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n"
    )
    path.write_bytes(head.encode() + pts.astype("<f4").tobytes())


def _fixture(src: Path, n: int = 10):
    rng = np.random.default_rng(0)
    (src / "clouds").mkdir(parents=True)
    stamps = 1000.0 + 0.1 * np.arange(n)
    rows = []
    for i, t in enumerate(stamps):
        sec, nsec = int(t), round((t % 1) * 1e9)
        _write_pcd(src / "clouds" / f"{sec}_{nsec:09d}.pcd", rng.normal(size=(50 + i, 4)))
        rows.append(f"{sec},{nsec},{i * 0.5},{0.1 * i},0.0,0.0,0.0,0.0,1.0")
    (src / "registered_poses.csv").write_text("sec,nsec,x,y,z,qx,qy,qz,qw\n" + "\n".join(rows) + "\n")
    return stamps


def test_conversion_roundtrip(tmp_path):
    stamps = _fixture(tmp_path / "ncd")
    bag, tum = tmp_path / "bag", tmp_path / "gt.tum"
    cd.main(["ncd", "--src", str(tmp_path / "ncd"), "--out", str(bag), "--gt-out", str(tum)])
    with AnyReader([bag]) as r:
        scans = [m for m in r.messages() if m[0].topic == cd.CLOUD_TOPIC]
        odom = [m for m in r.messages() if m[0].topic == cd.GT_TOPIC]
        sizes = [r.deserialize(m[2], m[0].msgtype).width for m in scans]
        stamp_ns = np.array([m[1] for m in scans])
        gt_x = np.array([r.deserialize(m[2], m[0].msgtype).pose.pose.position.x for m in odom])
    assert len(scans) == 10 and sizes == [50 + i for i in range(10)]
    assert np.allclose(stamp_ns / 1e9, stamps, atol=1e-9)
    assert np.allclose(gt_x, 0.5 * np.arange(10))
    g = np.loadtxt(tum)
    assert g.shape == (10, 8) and np.allclose(g[:, 0], stamps) and np.allclose(g[:, 1], gt_x)


def test_read_pcd_real_spires_header(tmp_path):
    # header copied from a real Oxford Spires lidar-clouds/*.pcd (keble-college-03): padding fields `_`, mixed types, 48 B/point
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("p0", "V4"), ("i", "<f4"), ("p1", "V4"),
                   ("t", "<f8"), ("ring", "<u2"), ("p2", "V14")])  # fmt: skip
    a = np.zeros(3, dt)
    a["x"], a["y"], a["z"], a["i"] = [1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]
    head = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z _ intensity _ timestamp ring _\n"
        "SIZE 4 4 4 1 4 1 8 2 1\nTYPE F F F U F U F U U\nCOUNT 1 1 1 4 1 4 1 1 14\nWIDTH 3\nHEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\nDATA binary\n"
    )
    p = tmp_path / "a.pcd"
    p.write_bytes(head.encode() + a.tobytes())
    out = cd.read_pcd(p)
    assert (
        np.allclose(out["x"], [1, 2, 3])
        and np.allclose(out["z"], [7, 8, 9])
        and np.allclose(out["intensity"], [10, 11, 12])
    )


def test_spires_gt_is_lidar_pose(tmp_path):
    # gt-tum.txt holds base-frame poses (wiki "Ground Truth"); configs/sensor.yaml: T_base_lidar = t (0, 0, 0.124), q (0, 0, 1, 0)
    src = tmp_path / "sp"
    (src / "lidar-clouds").mkdir(parents=True)
    _write_pcd(src / "lidar-clouds" / "1000.000000000.pcd", np.ones((5, 4)))
    (src / "gt-tum.txt").write_text("1000.0 1 2 3 0 0 0 1\n")
    cd.main(
        ["spires", "--src", str(src), "--out", str(tmp_path / "bag"), "--gt-out", str(tmp_path / "gt.tum")]
    )
    g = np.loadtxt(tmp_path / "gt.tum")
    assert np.allclose(g[1:4], [1, 2, 3.124]) and np.allclose(np.abs(g[4:8]), [0, 0, 1, 0])
