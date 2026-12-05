import math

import numpy as np

from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.sim.litesim.lidar2d import lidar2d
from hybrid_av.types import EgoState, ObjectClass, ObjectState

LO = np.array([-40.0, -40.0, -1.6])  # window low corner for a grid whose ego is at the origin
RES = 0.2


def cell(x, y, z):
    return tuple(int(v) for v in np.floor((np.array([x, y, z]) - LO) / RES + 1e-9))


def pt(*xyz):
    return np.array([xyz], dtype=float)


def test_scroll_keeps_world_fixed_cells():
    g = VoxelGrid()
    g.update(pt(5.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    before = g.log_odds()
    i, j, k = cell(5.1, 0.1, 0.1)
    assert before[i, j, k] == np.float32(0.85)
    g.scroll((0.6, 0.0, 0.0))  # 3 cells
    after = g.log_odds()
    assert after[i - 3, j, k] == before[i, j, k]
    assert np.array_equal(after[: 400 - 3], before[3:])  # every surviving cell moved with the world


def test_scroll_clears_entering_slab():
    g = VoxelGrid()
    g.update(pt(-39.9, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))  # in the first column, about to leave
    g.scroll((0.6, 0.0, 0.0))
    L = g.log_odds()
    assert not L[-3:].any()
    assert L.max() <= 0.0  # the hit left behind does not reappear in the recycled slab


def test_scroll_larger_than_window_resets():
    g = VoxelGrid()
    g.update(pt(5.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    g.scroll((100.0, 0.0, 0.0))
    assert not g.log_odds().any()
    g.update(pt(105.1, 0.1, 0.1), np.array([100.1, 0.1, 0.1]))
    assert g.occupied().sum() == 1
    g.scroll((100.0, 0.0, 50.0))
    assert not g.log_odds().any()


def test_hit_raises_cell_by_l_occ():
    g = VoxelGrid()
    g.update(pt(10.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    assert g.log_odds()[cell(10.1, 0.1, 0.1)] == np.float32(0.85)
    assert g.occupied().sum() == 1


def test_clamp_at_l_max():
    g = VoxelGrid()
    for _ in range(40):
        g.update(pt(10.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    assert g.log_odds()[cell(10.1, 0.1, 0.1)] == np.float32(3.5)
    assert g.log_odds().max() == np.float32(3.5)


def test_free_space_before_hit():
    g = VoxelGrid()
    g.update(pt(10.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    L = g.log_odds()
    i0, j, k = cell(0.1, 0.1, 0.1)
    assert np.all(L[i0 + 1 : i0 + 50, j, k] == np.float32(-0.4))
    assert L[i0 + 50, j, k] == np.float32(0.85)
    assert not L[i0 + 51 :].any()  # nothing behind the hit


def _dda(o, p):
    """Exact Amanatides-Woo traversal in cell units; the end cell is excluded."""
    c, end = np.floor(o).astype(int), np.floor(p).astype(int)
    d = p - o
    step = np.where(d > 0, 1, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tdelta = np.where(d != 0, np.abs(1.0 / d), np.inf)
        tmax = np.where(d != 0, (c + (step > 0) - o) / d, np.inf)
    out = []
    while (c != end).any() and len(out) < 2000:
        out.append(tuple(c))
        ax = int(np.argmin(tmax))
        c[ax] += step[ax]
        tmax[ax] += tdelta[ax]
    return out


def test_polar_free_matches_exact_dda():
    rng = np.random.default_rng(0)
    org = np.array([0.1, 0.1, 0.1])
    az = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    el = np.radians(np.linspace(-25, 10, 16))
    a, e = np.meshgrid(az, el)
    dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    pts = org + dirs * rng.uniform(5.0, 35.0, (len(dirs), 1))
    pts = pts[(pts[:, 2] > -1.5) & (pts[:, 2] < 4.7)]
    g = VoxelGrid()
    g.update(pts, org)
    L = g.log_odds()
    ref = np.zeros(L.shape, bool)
    for p in pts:
        for c in _dda((org - LO) / RES, (p - LO) / RES):
            ref[c] = True
    hit = np.zeros(L.shape, bool)
    hit[tuple(np.floor((pts - LO) / RES).astype(int).T)] = True
    ref &= ~hit
    free = L < 0
    iou = (free & ref).sum() / (free | ref).sum()
    assert iou >= 0.9, iou


def _observe_elsewhere(g, n):
    """n updates whose rays run along +x at y=0, far from the cells under test."""
    for _ in range(n):
        g.update(pt(30.1, 20.1, 0.1), np.array([0.1, 20.1, 0.1]))


def test_decay_fades_unobserved_cells():
    g = VoxelGrid()
    for _ in range(10):
        g.update(pt(-10.1, 0.1, 0.1), np.array([-9.1, 0.1, 0.1]))
    c = cell(-10.1, 0.1, 0.1)
    start = float(g.log_odds()[c])
    assert start > 0
    _observe_elsewhere(g, 34)
    assert abs(float(g.log_odds()[c]) / start - 0.98**34) < 1e-6


def test_decay_clears_occupancy():
    g = VoxelGrid()
    c = cell(-10.1, 0.1, 0.1)
    for _ in range(3):
        g.update(pt(-10.1, 0.1, 0.1), np.array([-9.1, 0.1, 0.1]))
    L0 = float(g.log_odds()[c])
    n = math.ceil(math.log(0.4 / L0) / math.log(0.98))
    for i in range(1, n + 1):
        _observe_elsewhere(g, 1)
        assert (g.occupied()[c]) == (i < n), i
        assert g.log_odds()[c] >= 0.0


def test_decayed_cell_becomes_unknown():
    g = VoxelGrid()
    g.update(pt(10.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    c = cell(5.1, 0.1, 0.1)  # free (-0.4), observed
    assert not g.unknown()[c]
    _observe_elsewhere(g, 35)  # 0.4 * 0.98**35 = 0.197 < 0.2
    assert g.unknown()[c]
    assert g.log_odds()[c] < 0.0


def test_scroll_follows_ego_z():
    g = VoxelGrid()
    xs, ys = np.meshgrid(np.arange(-5.0, 5.0, 0.2) + 0.1, np.arange(-5.0, 5.0, 0.2) + 0.1)
    for step in range(11):
        z = float(step)
        g.scroll((0.0, 0.0, z))
        ground = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z - 0.5)], 1)
        g.update(ground, np.array([0.1, 0.1, z + 1.0]))
        assert g.occupied()[:, :, 5].sum() == xs.size, (
            step
        )  # the plane stays at the same height in the window
    g2 = VoxelGrid()
    g2.update(pt(5.1, 0.1, -1.5), np.array([0.1, 0.1, 0.1]))  # bottom layer
    g2.scroll((0.0, 0.0, 1.0))  # 5 cells up
    assert not g2.log_odds()[:, :, -5:].any()
    assert not g2.occupied().any()


def test_blind_ring_stays_unknown():
    org = np.array([0.1, 0.1, 1.9])  # sensor 1.9 m above the ground at z = 0
    az = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    el = np.radians(np.linspace(-30, 10, 64))
    a, e = np.meshgrid(az, el)
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    down = d[:, 2] < 0
    t = np.where(down, org[2] / np.where(down, -d[:, 2], 1.0), 30.0)  # ground at z = 0 or 30 m out
    g = VoxelGrid()
    g.update(org + d * t[:, None], org)
    L = g.log_odds()
    ix, iy, iz = np.meshgrid(*(np.arange(n) for n in L.shape), indexing="ij")
    cx, cy, cz = (LO[0] + (ix + 0.5) * RES, LO[1] + (iy + 0.5) * RES, LO[2] + (iz + 0.5) * RES)
    rh = np.hypot(cx - org[0], cy - org[1])
    blind = (rh < 3.1) & (cz + 0.3 < org[2] - math.tan(math.radians(30)) * (rh + 0.3))
    assert blind.sum() > 100
    assert not L[blind].any()


def test_empty_cloud_noop():
    g = VoxelGrid()
    g.update(pt(10.1, 0.1, 0.1), np.array([0.1, 0.1, 0.1]))
    before = g.log_odds()
    g.update(np.zeros((0, 3)), np.array([0.1, 0.1, 0.1]))
    assert np.array_equal(g.log_odds(), before)


def test_nan_points_ignored():
    org = np.array([0.1, 0.1, 0.1])
    good = pt(10.1, 0.1, 0.1)
    bad = np.array([[np.nan, 1.0, 1.0], [1.0, np.inf, 0.0], [2.0, 2.0, -np.inf]])
    a, b = VoxelGrid(), VoxelGrid()
    a.update(np.vstack([bad, good]), org)
    b.update(good, org)
    assert np.array_equal(a.log_odds(), b.log_odds())


def test_points_outside_window_record_no_hit():
    org = np.array([0.1, 0.1, 0.1])
    out = np.array([[50.0, 0.0, 0.0], [0.0, -41.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, -2.0]])
    g = VoxelGrid()
    g.update(out, org)
    assert not (g.log_odds() > 0).any()


def test_hit_just_outside_window_carves_the_in_window_ray():
    org = np.array([0.1, 0.1, 0.1])
    g = VoxelGrid()
    g.update(pt(40.5, 0.1, 0.1), org)  # window edge is x = 40
    L = g.log_odds()
    i0, j, k = cell(0.1, 0.1, 0.1)
    assert np.all(L[i0 + 1 : 398, j, k] == np.float32(-0.4))
    assert not (L > 0).any()


def test_masked_points_carve_but_do_not_hit():
    org = np.array([0.1, 0.1, 0.1])
    g = VoxelGrid()
    g.update(pt(10.1, 0.1, 0.1), org, hit_mask=np.array([False]))
    L = g.log_odds()
    i0, j, k = cell(0.1, 0.1, 0.1)
    assert L[i0 + 50, j, k] <= 0.0
    assert not (L > 0).any()
    assert np.all(L[i0 + 1 : i0 + 50, j, k] == np.float32(-0.4))
    h = VoxelGrid()
    h.update(pt(10.1, 0.1, 0.1), org, hit_mask=np.array([True]))
    assert h.log_odds()[i0 + 50, j, k] == np.float32(0.85)


def test_thin_pole_survives_polar_carving():
    org = np.array([0.1, 0.1, 0.1])
    az = np.linspace(-0.3, 0.3, 69)  # 0.0088 rad apart
    pole_hit = np.abs(10.0 * np.tan(az) - 0.0) <= 0.1  # a 0.2 m pole 10 m ahead
    r = np.where(pole_hit, 10.0 / np.cos(az), 20.0 / np.cos(az))  # wall 20 m ahead
    pts = org + np.stack([r * np.cos(az), r * np.sin(az), np.zeros_like(az)], 1)
    assert pole_hit.sum() >= 2
    g = VoxelGrid()
    c = cell(10.1, 0.1, 0.1)
    for _ in range(10):
        g.update(pts, org)
        assert g.occupied()[c]
        assert g.log_odds()[c] > 0


def test_moving_box_ghosts_below_2pct():
    """A car crossing a static scene leaves < 2 % of its swept cells occupied 1 s after it has gone."""
    walls = [
        ObjectState(100 + i, ObjectClass.UNKNOWN, x, y, 1.5, 0.0, lx, ly, 3.0, 0.0, 0.0)
        for i, (x, y, lx, ly) in enumerate([(25, 0, 1, 50), (-25, 0, 1, 50), (0, 25, 50, 1), (0, -25, 50, 1)])
    ]
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mount = 0.7
    g = VoxelGrid()
    swept = np.zeros((400, 400, 32), bool)
    for step in range(60):  # 6 s at 10 Hz, 10 m/s along x at y = 6
        car = ObjectState(1, ObjectClass.CAR, -30.0 + step, 6.0, 0.75, 0.0, 4.5, 2.0, 1.5, 10.0, 0.0)
        pts, _ = lidar2d(ego, [*walls, car], slabs=((0.5, 0.9),), mount_z=mount)
        p = np.c_[pts[:, :2], np.full(len(pts), mount)]  # planar rays at the sensor height
        g.update(p, np.array([0.0, 0.0, mount]))
        swept |= g.occupied()
    base = VoxelGrid()
    for _ in range(60):
        pts, _ = lidar2d(ego, walls, slabs=((0.5, 0.9),), mount_z=mount)
        base.update(np.c_[pts[:, :2], np.full(len(pts), mount)], np.array([0.0, 0.0, mount]))
    static = base.occupied()
    for _ in range(10):  # the car has left: 1 s of scans of the empty scene
        pts, _ = lidar2d(ego, walls, slabs=((0.5, 0.9),), mount_z=mount)
        g.update(np.c_[pts[:, :2], np.full(len(pts), mount)], np.array([0.0, 0.0, mount]))
    ghosts = swept & ~static
    assert ghosts.sum() > 50
    assert (g.occupied() & ghosts).sum() / ghosts.sum() < 0.02
