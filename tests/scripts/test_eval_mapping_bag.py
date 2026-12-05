import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("eval_mapping_bag", ROOT / "scripts/eval_mapping_bag.py")
em = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(em)
import detect_bag as db

WALL = np.column_stack([np.full(40, 10.0), np.linspace(-4, 4, 40)])


def test_mapping_iou_perfect_map_is_one():
    s = em.cells(WALL, 0.2)
    assert em.occupancy_iou(s, s, (0.0, 0.0), 30.0) == 1.0


def test_mapping_iou_empty_map_is_zero():
    assert em.occupancy_iou(set(), em.cells(WALL, 0.2), (0.0, 0.0), 30.0) == 0.0


def test_mapping_iou_ignores_cells_beyond_radius():
    far = em.cells(WALL + [100.0, 0.0], 0.2)
    assert em.occupancy_iou(em.cells(WALL, 0.2) | far, em.cells(WALL, 0.2), (0.0, 0.0), 30.0) == 1.0


def test_ghost_ratio_hand_case():
    static = em.cells(WALL, 0.2)
    ghosts = em.cells(np.array([[0.0, 20.0], [5.0, -20.0]]), 0.2)  # 2 cells with no static cell near
    assert em.ghost_ratio(static | ghosts, static) == pytest.approx(2 / (len(static) + 2))
    assert em.ghost_ratio(static, static) == 0.0 and em.ghost_ratio(set(), static) == 0.0


def test_static_grid_excludes_actor_tags():
    pts = np.array([[1.0, 1.0, 0.5], [5.0, 5.0, 0.5], [9.0, 9.0, 0.5]])
    tags = np.array([3, 14, 12])  # building, car, pedestrian
    assert em.static_cells(pts, tags, (3, 4, 5), 0.2) == em.cells(pts[:1, :2], 0.2)


def _cloud(ts, ns, pts, tags=None):
    names = ["x", "y", "z", "intensity"] + (["object_tag"] if tags is not None else [])
    rec = np.zeros(
        len(pts),
        dtype=[(n, "<f4") for n in names[:4]] + ([("object_tag", "<u4")] if tags is not None else []),
    )
    for i, n in enumerate(names[:4]):
        rec[n] = pts[:, i] if i < 3 else 1.0
    if tags is not None:
        rec["object_tag"] = tags
    m = db.blank(ts, "sensor_msgs/msg/PointCloud2", height=1, width=len(pts), point_step=rec.dtype.itemsize)
    m.header.stamp.sec, m.header.stamp.nanosec = ns // 10**9, ns % 10**9
    off = {n: rec.dtype.fields[n][1] for n in names}
    m.fields = [db.blank(ts, "sensor_msgs/msg/PointField", name=n, offset=off[n], datatype=6 if n == "object_tag" else 7, count=1)
                for n in names]  # fmt: skip
    m.data = rec.view(np.uint8).ravel()
    return m


def test_replay_on_synthetic_wall_bag(tmp_path):
    ts, mount = db.typestore(), 1.9
    wall = np.array([[10.0, y, z] for y in np.linspace(-4, 4, 41) for z in (0.5, 1.0, 1.5)])
    items = []
    for k in range(40):
        ns = k * 10**8
        sensor = wall - [0, 0, mount]
        items.append((em.LIDAR, ns, "sensor_msgs/msg/PointCloud2", _cloud(ts, ns, sensor)))
        items.append(
            (em.SEM, ns, "sensor_msgs/msg/PointCloud2", _cloud(ts, ns, sensor, np.full(len(wall), 3)))
        )
        od = db.blank(ts, "nav_msgs/msg/Odometry")
        od.header.stamp.sec, od.header.stamp.nanosec = ns // 10**9, ns % 10**9
        od.pose.pose.orientation.w = 1.0
        items.append((em.EGO, ns, "nav_msgs/msg/Odometry", od))
    db.write_bag(tmp_path / "bag", items, ts)
    res = em.main(["--bag", str(tmp_path / "bag"), "--out", str(tmp_path / "o"), "--mount-z", str(mount)])
    assert res["iou_mean"] > 0.9 and res["ghost_ratio"] < 0.02 and res["blocked_frac"] == 0.0
    assert (tmp_path / "o" / "mapping.md").exists()
