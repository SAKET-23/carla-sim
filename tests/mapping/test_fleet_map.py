import numpy as np

from hybrid_av.mapping.fleet_map import FleetMap, fill_unknown

ORIGIN = np.zeros(3)


def scene(dx=0.0, dy=0.0, yaw=0.0):
    """Ground plane, a wall at x = 10.05 and a perpendicular wall at y = 8.05 (non-degenerate for ICP)."""
    g = np.mgrid[-4:12:0.2, -4:12:0.2].reshape(2, -1).T
    ground = np.c_[g, np.full(len(g), -1.5)]
    a = np.mgrid[-4:8:0.1, -1.5:0.5:0.1].reshape(2, -1).T
    w1 = np.c_[np.full(len(a), 10.05), a[:, 0], a[:, 1]]
    b = np.mgrid[-4:10:0.1, -1.5:0.5:0.1].reshape(2, -1).T
    w2 = np.c_[b[:, 0], np.full(len(b), 8.05), b[:, 1]]
    p = np.vstack([ground, w1, w2])
    c, s = np.cos(yaw), np.sin(yaw)
    return p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [dx, dy, 0]


def wall_only(y0=-4, y1=4):
    a = np.mgrid[y0:y1:0.1, -1.0:0.5:0.1].reshape(2, -1).T
    return np.c_[np.full(len(a), 10.05), a[:, 0], a[:, 1]]


def occupied_cells(fm, half=16.0):
    L = fm.crop((0.0, 0.0), half)
    return np.argwhere(L > 0.4)


def test_two_vehicles_same_wall_one_wall():
    fm = FleetMap()
    w = wall_only()
    fm.integrate(1, w, ORIGIN, 0.0)
    one = fm.crop((0.0, 0.0), 16.0).copy()
    fm.integrate(2, w, np.array([0.0, 3.0, 0.0]), 0.0)
    cells = occupied_cells(fm)
    assert len(np.unique(cells[:, 0])) == 1  # a single cell thick in x, not two walls
    assert (one > 0.4).sum() == len(cells)  # no new occupied cells
    assert fm.crop((0.0, 0.0), 16.0).max() > one.max()  # evidence accumulates


def test_blocks_allocated_lazily():
    fm = FleetMap()
    assert fm.n_blocks == 0
    fm.integrate(1, wall_only(), ORIGIN, 0.0)
    n = fm.n_blocks
    assert 0 < n <= 4
    fm.crop((300.0, 300.0), 10.0)
    assert fm.n_blocks == n  # reading allocates nothing


def test_icp_recovers_0p3m_offset():
    fm = FleetMap()
    fm.integrate(1, scene(), ORIGIN, 0.0)
    T, fit = fm.align(scene(dx=0.3, dy=-0.2, yaw=0.02), np.eye(4))
    moved = scene(dx=0.3, dy=-0.2, yaw=0.02)
    back = moved @ T[:3, :3].T + T[:3, 3]
    # pose error (mean displacement), not per-point scatter. Point-to-plane on the raw points: bound 0.05 m, half the
    # 0.1 m spacing of the walls (the old cell-centre ICP was limited to 0.15 m by the 0.2 m cells)
    assert np.linalg.norm((back - scene()).mean(0)) < 0.05
    assert np.abs(back - scene()).max() < 0.2
    assert fit > 0.8


def test_icp_zero_offset_stays_put():
    fm = FleetMap()
    fm.integrate(1, scene(), ORIGIN, 0.0)
    T, fit = fm.align(scene(), np.eye(4))
    assert np.linalg.norm(T[:3, 3]) < 0.02 and abs(T[2, 3]) < 1e-9 and fit > 0.9


def test_icp_keeps_z_fixed_on_a_ground_only_scan():
    fm = FleetMap()
    ground = scene()[: 80 * 80]  # the floor alone constrains only z: nothing may slide in the plane or move z
    fm.integrate(1, ground, ORIGIN, 0.0)
    T, _ = fm.align(ground + [0.0, 0.0, 0.3], np.eye(4))
    assert np.linalg.norm(T[:2, 3]) < 0.02 and T[2, 3] == 0.0


def test_icp_rejected_below_fitness():
    fm = FleetMap(min_fitness=0.5)
    fm.integrate(1, scene(), ORIGIN, 0.0)
    far = scene() + [60.0, 60.0, 0.0]
    init = np.eye(4)
    T, fit = fm.align(far, init)
    assert fit < 0.5 and np.array_equal(T, init)  # rejected: the caller keeps its own pose


def test_shared_layer_fills_occluded_cells_only():
    own = np.zeros((4, 4, 2), np.float32)
    own[0, 0] = 1.5  # own: occupied
    own[1, 1] = -1.0  # own: free
    fleet = np.full_like(own, 2.0)
    out = fill_unknown(own, fleet)
    assert out[0, 0, 0] == 1.5 and out[1, 1, 0] == -1.0  # observed cells untouched
    assert out[2, 2, 0] == 2.0  # unknown cell takes the fleet value


def test_delay_and_loss_parameters():
    w = wall_only()
    late = FleetMap(delay_s=0.2)
    late.integrate(1, w, ORIGIN, stamp=1.0, now=1.5)  # 0.5 s old
    assert late.n_blocks == 0 and late.n_dropped_late == 1
    late.integrate(1, w, ORIGIN, stamp=1.4, now=1.5)  # 0.1 s old
    assert late.n_blocks > 0

    def kept(seed):
        fm = FleetMap(loss=0.1, seed=seed)
        for k in range(1000):
            fm.integrate(1, w[:5], ORIGIN, stamp=float(k))
        return fm.n_dropped_loss

    assert kept(3) == kept(3) and 60 < kept(3) < 140  # reproducible, about 10 %


def test_crop_empty_region_is_unknown():
    fm = FleetMap()
    L = fm.crop((0.0, 0.0), 8.0)
    assert L.shape == (80, 80, 32) and not L.any()
