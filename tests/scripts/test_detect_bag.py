import importlib.util
from pathlib import Path

import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.types import ObjectClass

_SPEC = importlib.util.spec_from_file_location(
    "detect_bag", Path(__file__).resolve().parents[2] / "scripts/detect_bag.py"
)
db = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(db)


def cloud_msg(ts, sec, n=50):
    m = db.blank(ts, "sensor_msgs/msg/PointCloud2", height=1, width=n, point_step=16, row_step=16 * n)
    m.header.stamp.sec, m.header.stamp.nanosec = sec, 500
    m.fields = [db.blank(ts, "sensor_msgs/msg/PointField", name=k, offset=4 * i, datatype=7, count=1)
                for i, k in enumerate(("x", "y", "z", "intensity"))]  # fmt: skip
    m.data = np.random.default_rng(sec).random((n, 4)).astype("<f4").view(np.uint8).ravel()
    return m


def test_detect_bag_stub_detector_roundtrip(tmp_path):
    ts = db.typestore()
    items = [
        (db.LIDAR, s * 10**9 + 500, "sensor_msgs/msg/PointCloud2", cloud_msg(ts, s)) for s in range(1, 5)
    ]
    db.write_bag(tmp_path / "in", items, ts)
    seen = []

    def stub(points):
        seen.append(points.shape)
        return [Box3D(5.0, 1.0, 0.5, 4.0, 1.8, 1.5, 0.3, ObjectClass.CAR, 0.9)]

    assert db.detect_bag(tmp_path / "in", tmp_path / "out", stub) == 4
    assert seen == [(50, 4)] * 4
    out = list(db.read_bag(tmp_path / "out", {db.LIDAR, db.DETS}, ts))
    dets = [m for t, _, m in out if t == db.DETS]
    clouds = [m for t, _, m in out if t == db.LIDAR]
    assert len(dets) == len(clouds) == 4
    for d, c in zip(dets, clouds, strict=True):
        assert db.stamp_ns(d) == db.stamp_ns(c)
        (b,) = db.boxes_from_msg(d)
        assert (b.x, b.cls) == (5.0, ObjectClass.CAR) and abs(b.yaw - 0.3) < 1e-9
