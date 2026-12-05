import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from hybrid_av.localization.map_matching import MatchResult, accept_match, register_scan
from hybrid_av.mapping.offline import (
    MapLeakError,
    assert_not_source,
    build_blocks,
    build_drivable,
    make_meta,
    save_map,
    voxel_downsample,
)


def _se3(x=0.0, y=0.0, yaw=0.0, z=0.0):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def _wall(a, b, h=3.0, step=0.15):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(np.linalg.norm(b - a) / step) + 1
    xy = a + np.linspace(0, 1, n)[:, None] * (b - a)
    z = np.arange(0.0, h, step)
    return np.array([[*p, zz] for p in xy for zz in z])


def _scene():
    """Asymmetric street block: ground, three building walls with an offset corner, poles."""
    g = np.mgrid[-60:60:0.4, -60:60:0.4].reshape(2, -1).T
    ground = np.c_[g, np.zeros(len(g))]
    walls = [
        _wall((-40, 12), (30, 12)),
        _wall((30, 12), (30, 40), h=6),
        _wall((-40, -15), (10, -15)),
        _wall((10, -15), (10, -30), h=5),
        _wall((-40, -15), (-40, 12)),
        _wall((35, -10), (35, 5), h=4),
    ]
    poles = [_wall((px, py), (px + 0.2, py), h=4) for px, py in [(5, 5), (-12, -6), (18, -4), (-25, 4)]]
    return np.vstack([ground, *walls, *poles])


def _map_crop(scene, center=(0.0, 0.0), r=70.0):
    p = scene[np.hypot(scene[:, 0] - center[0], scene[:, 1] - center[1]) <= r]
    return voxel_downsample(np.c_[p, np.ones(len(p))].astype(np.float32), 0.4)


def _scan(scene, T_true, seed=0, r=45.0, noise=0.02):
    """Scene points within r of the sensor, in the sensor frame, subsampled and noisy."""
    rng = np.random.default_rng(seed)
    d = np.hypot(scene[:, 0] - T_true[0, 3], scene[:, 1] - T_true[1, 3])
    p = scene[d <= r]
    p = p[rng.random(len(p)) < 0.5]
    loc = (p - T_true[:3, 3]) @ T_true[:3, :3] + rng.normal(0, noise, p.shape)
    return np.c_[loc, np.ones(len(loc))].astype(np.float32)


def _err(T, T_true):
    dT = np.linalg.inv(T_true) @ T
    return float(np.linalg.norm(dT[:2, 3])), float(abs(np.arctan2(dT[1, 0], dT[0, 0])))


TRUE = _se3(3.0, 1.0, 0.3, z=1.8)  # sensor 1.8 m above the ground


@pytest.fixture(scope="module")
def scene():
    return _scene()


def test_converges_from_2m_5deg(scene):
    for sx, sy, yaw in [(2.0, 0.0, 5.0), (0.0, -2.0, -5.0), (1.4, 1.4, 5.0), (-1.4, 1.4, -5.0)]:
        T0 = TRUE @ _se3(sx, sy, np.radians(yaw))
        res = register_scan(_scan(scene, TRUE), _map_crop(scene), T0)
        d, a = _err(res.T, TRUE)
        assert d < 0.1 and a < np.radians(0.5), (sx, sy, yaw, d, a)
        assert accept_match(res)


def test_icp_method_also_converges(scene):
    res = register_scan(
        _scan(scene, TRUE), _map_crop(scene), TRUE @ _se3(1.0, 1.0, np.radians(3)), method="icp"
    )
    assert _err(res.T, TRUE)[0] < 0.15


def _sparse_scene():
    """Open lot: poles at least 12 m apart, no ground returns, so the capture basin is narrow."""
    pts = [(8, 6), (-14, 10), (20, -12), (-5, -20), (30, 15), (-30, -8), (2, 28), (-22, 24), (38, -25)]
    return np.vstack([_wall((px, py), (px + 0.3, py), h=5, step=0.1) for px, py in pts])


def test_wrong_basin_rejected():
    sc = _sparse_scene()
    T0 = TRUE @ _se3(5.0, 0.0, np.radians(15))
    res = register_scan(_scan(sc, TRUE, r=50), _map_crop(sc), T0)
    assert res.fitness < 0.5 or res.degenerate, (res.fitness, _err(res.T, TRUE))
    assert not accept_match(res)


def _ground(r=60):
    g = np.mgrid[-r:r:0.4, -r:r:0.4].reshape(2, -1).T
    return np.c_[g, np.zeros(len(g))]


def test_ground_only_overlap_rejected():
    ground = _ground()
    map_scene = np.vstack([ground, _wall((10, 10), (30, 10)), _wall((-20, -15), (-20, 5))])
    scan_scene = np.vstack([ground, _wall((10, -10), (30, -10)), _wall((-5, 20), (-5, 35))])  # other walls
    scan = _scan(scan_scene, TRUE)
    res = register_scan(scan, _map_crop(map_scene), TRUE @ _se3(1.0, 0.0, np.radians(3)))
    assert (scan[:, 2] < -1.7).mean() > 0.5  # the old all-points fitness would have passed
    assert res.fitness < 0.5 and not accept_match(res)


def _facade_scene(period=12.0, n=10):
    """Street with ground and identical 8 m building blocks every `period` m on both sides."""
    xs = (np.arange(n) - n / 2) * period
    walls = [_wall((x, s * 10), (x + 8, s * 10), h=6) for x in xs for s in (1, -1)]
    return np.vstack([_ground(), *walls])


def test_aliasing_facade_recovers_or_rejects():
    sc = _facade_scene()
    mp = _map_crop(sc)
    for sign in (1, -1):
        for seed in range(3):
            T_true = _se3(2.0 * seed, 0.5, 0.0, z=1.8)
            res = register_scan(_scan(sc, T_true, seed=seed), mp, T_true @ _se3(sign * 12.0, 0.0, 0.0))
            ok = (not accept_match(res)) or _err(res.T, T_true)[0] < 0.3
            assert ok, (sign, seed, res.fitness, _err(res.T, T_true))


def test_rich_scene_basin_is_wider_than_5m_15deg(scene):
    # a street block with ground and walls pulls a 5 m / 15 deg start back onto the true pose
    res = register_scan(_scan(scene, TRUE), _map_crop(scene), TRUE @ _se3(5.0, 0.0, np.radians(15)))
    assert accept_match(res) and _err(res.T, TRUE)[0] < 0.1


def test_rejects_low_fitness():
    assert not accept_match(MatchResult(np.eye(4), np.eye(6), 0.3, False))
    assert accept_match(MatchResult(np.eye(4), np.eye(6), 0.8, False))


def test_map_factor_rejected_when_flagged():
    graph = MagicMock()
    for fit, deg in [(0.9, True), (0.4, False)]:
        res = MatchResult(np.eye(4), np.eye(6), fit, deg)
        if accept_match(res):
            graph.add_map_pose(0.0, res.T, res.cov)
    graph.add_map_pose.assert_not_called()


def test_flags_degenerate_corridor():
    walls = np.vstack([_wall((-60, 3), (60, 3)), _wall((-60, -3), (60, -3))])
    g = np.mgrid[-60:60:0.4, -3:3:0.4].reshape(2, -1).T
    corridor = np.vstack([walls, np.c_[g, np.zeros(len(g))]])
    res = register_scan(_scan(corridor, np.eye(4)), _map_crop(corridor), _se3(0.5, 0.0, 0.0))
    assert res.degenerate and not accept_match(res)


def test_flags_nondegenerate_scene(scene):
    assert not register_scan(_scan(scene, TRUE), _map_crop(scene), TRUE).degenerate


def test_moved_cars_still_within_tolerance(scene):
    rng = np.random.default_rng(3)
    scan = _scan(scene, TRUE)
    k = len(scan) // 10
    box = np.c_[rng.uniform(4, 6, k), rng.uniform(-6, -2, k), rng.uniform(0, 1.6, k), np.ones(k)]
    scan[rng.choice(len(scan), k, replace=False)] = box.astype(np.float32)
    res = register_scan(scan, _map_crop(scene), TRUE @ _se3(0.5, -0.5, np.radians(2)))
    assert _err(res.T, TRUE)[0] < 0.1


def test_map_match_factor_rejects_same_bag_map(tmp_path):
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "bag_meta.json").write_text(json.dumps({"sequence": "coverage_town03"}))
    (bag / "a.bin").write_bytes(b"x")
    cloud = np.zeros((4, 4), np.float32)
    meta = make_meta("t", (0, 0), "gt", "none", [bag], {})
    save_map(tmp_path / "m", cloud, build_blocks(cloud), build_drivable(cloud, []), meta)
    with pytest.raises(MapLeakError):
        assert_not_source(tmp_path / "m", bag)


def test_kidnapped_start_recovers(scene):
    # stand-in for the graph (FusionGraph, A10/A11, is not merged): odometry-propagated estimate,
    # replaced by each accepted match at 2 Hz; the car drives 5 m/s along x.
    mp = _map_crop(scene)
    est = _se3(-20.0, -2.0, 0.0, z=1.8) @ _se3(2.0, 0.0, np.radians(5))  # start 2 m / 5 deg off
    for k in range(20):  # 10 s
        true = _se3(-20.0 + 2.5 * (k + 1), -2.0, 0.0, z=1.8)
        est = est @ _se3(2.5, 0.0, 0.0)
        res = register_scan(_scan(scene, true, seed=k), mp, est)
        if accept_match(res):
            est = res.T
    assert _err(est, true)[0] < 0.3
