import hashlib
import json
import os
import time

import numpy as np
import pytest

from hybrid_av.mapping.offline import (
    MapLeakError,
    accumulate,
    assert_not_source,
    build_blocks,
    build_cloud,
    build_drivable,
    chamfer,
    check_map_quality,
    crop,
    load_map,
    make_meta,
    map_to_world,
    occupancy_iou,
    remove_dynamic,
    save_map,
    umeyama_se3_align,
    voxel_downsample,
    world_to_map,
)
from hybrid_av.types import ObjectClass, ObjectState


def _pose(t, yaw=0.0):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def _grid(n=20, step=0.05):
    g = np.arange(n) * step
    x, y = np.meshgrid(g, g)
    return np.c_[x.ravel(), y.ravel(), np.zeros(n * n), np.ones(n * n)]


def test_accumulate_identity_pose_is_union():
    a, b = _grid(4), _grid(3) + 5
    out = accumulate([a, b], [np.eye(4)] * 2)
    assert out.shape == (len(a) + len(b), 4)
    np.testing.assert_allclose(out, np.vstack([a, b]))


def test_accumulate_applies_pose_translation():
    out = accumulate([np.array([[1.0, 0, 0, 7.0]])], [_pose([10, 0, 0])])
    np.testing.assert_allclose(out, [[11, 0, 0, 7.0]])


def test_voxel_downsample_one_point_per_voxel():
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 1, (500, 3)), rng.uniform(size=500)]
    out = voxel_downsample(p, 0.2)
    assert len(out) == len(np.unique(np.floor(p[:, :3] / 0.2), axis=0))
    assert len(np.unique(np.floor(out[:, :3] / 0.2), axis=0)) == len(out)


def test_voxel_downsample_centroid():
    p = np.array([[0.02, 0.02, 0.02, 1.0], [0.06, 0.04, 0.10, 3.0], [0.5, 0.5, 0.5, 9.0]])
    out = voxel_downsample(p, 0.2)
    got = out[np.argsort(out[:, 0])]
    np.testing.assert_allclose(got[0], [0.04, 0.03, 0.06, 2.0])
    np.testing.assert_allclose(got[1], [0.5, 0.5, 0.5, 9.0])


def test_chamfer_zero_for_same_cloud():
    assert chamfer(_grid(), _grid()) == 0.0


def test_chamfer_equals_known_shift():
    a = _grid(100, 0.02)[:, :3]  # a plane; the shift is off-plane so every NN distance is the shift
    assert abs(chamfer(a, a + [0, 0, 0.1]) - 0.1) < 1e-9


def test_iou_one_for_same_cloud():
    assert occupancy_iou(_grid(), _grid()) == 1.0


def test_iou_half_for_half_overlap():
    a = np.c_[np.arange(0.1, 4.0, 0.2), np.zeros(20), np.zeros(20)]  # 20 voxels
    b = a.copy()
    b[:, 0] += 2.0  # 10 voxels shared: 10 / 30
    assert abs(occupancy_iou(a, b) - 10 / 30) < 1e-9
    c = a[:10]
    assert abs(occupancy_iou(a, c) - 0.5) < 1e-9


def test_align_removes_rigid_offset():
    rng = np.random.default_rng(1)
    gt = np.cumsum(rng.normal(size=(30, 3)), axis=0)
    ang = 0.7
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    est = gt @ R.T + [3.0, -2.0, 1.0]
    T = umeyama_se3_align(est, gt)
    back = est @ T[:3, :3].T + T[:3, 3]
    assert np.abs(back - gt).max() < 1e-9


def _static_and_moving():
    rng = np.random.default_rng(0)
    wall = np.c_[np.full(200, 5.0), rng.uniform(-5, 5, 200), rng.uniform(0, 2, 200), np.ones(200)]
    box = np.c_[rng.uniform(2, 4, 60), rng.uniform(-1, 1, 60), rng.uniform(0, 1.5, 60), np.ones(60)]
    prop = np.c_[rng.uniform(-3, -2, 20), rng.uniform(3, 4, 20), rng.uniform(0, 1, 20), np.ones(20)]
    scan = np.vstack([wall, box, prop])
    labels = np.r_[np.full(200, -1), np.full(60, 7), np.full(20, 8)]
    return scan, labels, wall, box, prop


def test_removal_labels_keeps_static():
    scan, labels, wall, _, prop = _static_and_moving()
    poses = [np.eye(4)] * 2
    pts = accumulate([scan, scan], poses)
    out = remove_dynamic(pts, [scan, scan], poses, "labels", labels=[labels, labels], speeds={7: 3.0, 8: 0.0})
    assert len(out) == 2 * (len(wall) + len(prop))  # box gone; parked prop (speed 0) and wall stay
    assert not ((out[:, 0] > 1.9) & (out[:, 0] < 4.1) & (np.abs(out[:, 1]) < 1.1)).any()


def test_removal_tracks_uses_boxes():
    scan, _, wall, _, prop = _static_and_moving()
    T = np.eye(4)
    T[:3, 3] = [10, 0, 0]  # scan is placed 10 m along x in the map
    pts = accumulate([scan], [T])
    t = ObjectState(1, ObjectClass.CAR, 13.0, 0.0, 0.75, 0.0, 2.5, 2.5, 2.0, 0.0, 0.0)
    out = remove_dynamic(pts, [scan], [T], "tracks", tracks=[[t]], inflate=0.0)
    assert len(out) == len(wall) + len(prop)


def _corridor(shift):
    """Out-and-back drive between two walls; poses after halfway are off by `shift` m in y."""
    rng = np.random.default_rng(3)
    xs = np.r_[np.linspace(0, 40, 41), np.linspace(40, 0, 41)]
    scans, poses = [], []
    for k, x in enumerate(xs):
        gx = rng.uniform(x - 12, x + 12, 500)
        w = np.c_[gx, rng.choice([-3.0, 3.0], 500), rng.uniform(0.5, 2.5, 500)] + rng.normal(
            0, 0.01, (500, 3)
        )
        scans.append(np.c_[w - [x, 0, 0], np.ones(500)])
        T = np.eye(4)
        T[:3, 3] = [x, shift if k > 40 else 0.0, 0]
        poses.append(T)
    return accumulate(scans, poses)


def test_double_wall_detected():
    clean = check_map_quality(voxel_downsample(_corridor(0.0), 0.05))
    bad = check_map_quality(voxel_downsample(_corridor(0.3), 0.05))
    assert bad["double_wall"] and not clean["double_wall"]
    assert bad["score"] > clean["score"]


def _bag(tmp_path, name, payload=b"x", seq=None):
    d = tmp_path / name
    d.mkdir()
    (d / "data.mcap").write_bytes(payload)
    if seq:
        (d / "bag_meta.json").write_text(json.dumps({"sequence": seq}))
    return d


def _cloud(n=300, seed=0, span=20.0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-span, span, (n, 2)), rng.uniform(0, 3, n), rng.uniform(size=n)].astype(
        np.float32
    )


def _save(tmp_path, cloud, bags=()):
    meta = make_meta("Town10HD", (100.0, -50.0), "gt", "labels", bags, {"res": 0.2})
    d = tmp_path / "map"
    save_map(d, cloud, build_blocks(cloud), build_drivable(cloud[:, :3], []), meta)
    return d, meta


def test_save_load_roundtrip(tmp_path):
    c = _cloud()
    d, meta = _save(tmp_path, c)
    m = load_map(d)
    np.testing.assert_array_equal(m.points, c)
    assert m.meta == meta
    assert m.normals.shape == (len(c), 3) and m.normals.dtype == np.float16
    assert {p.name for p in d.iterdir()} == {
        "cloud.pcd",
        "cloud_normals.npz",
        "blocks.npz",
        "drivable.npz",
        "meta.json",
    }


def test_meta_has_sha256_of_sources(tmp_path):
    b = _bag(tmp_path, "bag_a", b"hello", seq="coverage_town10hd")
    meta = make_meta("Town10HD", (0.0, 0.0), "gt", "none", [b], {})
    (src,) = meta["sources"]
    assert src["bag"] == "bag_a" and src["sequence"] == "coverage_town10hd"
    assert src["sha256"] == hashlib.sha256(b"data.mcap" + hashlib.sha256(b"hello").digest()).hexdigest()
    assert (
        meta["removal"] == "none" and meta["y_flip"] is True and meta["frame"] == "map" and meta["git_hash"]
    )


def test_origin_and_y_flip_roundtrip(tmp_path):
    d, _ = _save(tmp_path, _cloud())
    origin = load_map(d).meta["origin"]
    w = np.array([[130.0, -20.0, 1.5], [90.0, -70.0, 0.0]])
    m = world_to_map(w, origin)
    np.testing.assert_allclose(m, [[30.0, -30.0, 1.5], [-10.0, 20.0, 0.0]])  # y negated about the origin
    np.testing.assert_allclose(map_to_world(m, origin), w)


def test_crop_returns_only_points_in_disc(tmp_path):
    c = _cloud(5000, span=60.0)
    d, _ = _save(tmp_path, c)
    out = crop(load_map(d), (10.0, -5.0), 15.0)
    want = c[np.hypot(c[:, 0] - 10.0, c[:, 1] + 5.0) <= 15.0]
    assert len(out) == len(want) > 0
    assert np.hypot(out[:, 0] - 10.0, out[:, 1] + 5.0).max() <= 15.0
    assert (out[np.lexsort(out.T)] == want[np.lexsort(want.T)]).all()


def _crop_time(tmp_path, n, span):
    d, _ = _save(tmp_path / f"m{n}", _cloud(n, span=span))
    m = load_map(d)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        crop(m, (0.0, 0.0), 30.0)
        ts.append(time.perf_counter() - t0)
    return min(ts)


def test_crop_cost_independent_of_map_size(tmp_path):
    (tmp_path / "m20000").mkdir()
    (tmp_path / "m200000").mkdir()
    # same density: 10x the points over 10x the area
    small = _crop_time(tmp_path, 20000, 100.0)
    big = _crop_time(tmp_path, 200000, 100.0 * 10**0.5)
    assert big < 2 * small + 2e-4


@pytest.mark.benchmark
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing")
def test_crop_under_10_ms(tmp_path):
    (tmp_path / "m100000").mkdir()
    assert _crop_time(tmp_path, 100000, 100.0) < 0.010


def test_localise_refuses_source_bag(tmp_path):
    b = _bag(tmp_path, "bag_a", b"hello", seq="coverage_town10hd")
    d, _ = _save(tmp_path, _cloud(), [b])
    with pytest.raises(MapLeakError):
        assert_not_source(d, b)
    assert_not_source(d, _bag(tmp_path, "other", b"different", seq="drive_1"))


def test_localise_refuses_reencoded_source_bag(tmp_path):
    b = _bag(tmp_path, "bag_a", b"hello", seq="coverage_town10hd")
    d, _ = _save(tmp_path, _cloud(), [b])
    copy = _bag(tmp_path, "bag_a_mcap", b"re-encoded bytes", seq="coverage_town10hd")
    with pytest.raises(MapLeakError):
        assert_not_source(d, copy)


def test_build_is_byte_identical():
    scan, labels, *_ = _static_and_moving()
    args = ([scan, scan], [np.eye(4)] * 2)
    kw = {"removal": "labels", "labels": [labels, labels], "speeds": {7: 3.0}}
    a, b = build_cloud(*args, **kw), build_cloud(*args, **kw)
    assert hashlib.sha256(a.tobytes()).digest() == hashlib.sha256(b.tobytes()).digest()


def test_drivable_raster_is_ground_inside_polygon():
    g = np.array([[x, y, 0.0] for x in np.arange(0.1, 10, 0.2) for y in np.arange(0.1, 10, 0.2)])
    poly = np.array([[0, 0], [5, 0], [5, 10], [0, 10.0]])
    r = build_drivable(g, [poly])
    assert r["raster"].shape == (50, 50) and r["raster"][:, :25].all() and not r["raster"][:, 25:].any()
