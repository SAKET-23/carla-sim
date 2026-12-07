import math
import time

import numpy as np

from hybrid_av.mapping.costmap import LANE_COST, UNKNOWN_COST, build_costmap, cost_at
from hybrid_av.mapping.dynamic import radar_dynamic_cells
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.perception.base import RadarDetection
from hybrid_av.tracking.radar import RadarExtrinsic
from hybrid_av.types import EgoState

R_INS, R_INF, K = 1.0, 1.5, 3.0
RES, LO = 0.2, -40.0  # window low corner in x, y for an ego at the origin


def scene(unknown=False):
    """Fresh grid with every voxel known free (or unknown); ego at the origin, window z from -1.6."""
    g = VoxelGrid()
    L = np.full(g._n, 0.0 if unknown else -1.0, np.float32)
    return g, L


def put(L, x, y, z, v=2.0):
    L[int((x - LO) / RES), int((y - LO) / RES), int((z + 1.6) / RES + 1e-9)] = v


def commit(g, L):
    g._L[...] = np.roll(L, g._i0, axis=(0, 1, 2))
    return g


def build(g, ground=0.0, corridor=None, dynamic=None, **kw):
    nx, ny, _ = g._n
    gz = np.full((nx, ny), ground) if np.isscalar(ground) else ground
    dyn = np.zeros((nx, ny), bool) if dynamic is None else dynamic
    return build_costmap(g, gz, corridor, dyn, r_inscribed=R_INS, r_inflate=R_INF, k=K, **kw)


def cell(cm, x, y):
    return cm.cost[int((y - LO) / RES), int((x - LO) / RES)]


def test_overpass_cell_is_free():
    g, L = scene()
    put(L, 10.0, 0.0, 3.0)
    assert cell(build(commit(g, L)), 10.0, 0.0) == 0


def test_kerb_below_h_lo_not_lethal():
    g, L = scene()
    put(L, 10.0, 0.0, 0.15)
    assert cell(build(commit(g, L)), 10.0, 0.0) < 253


def test_bollard_cell_is_lethal():
    g, L = scene()
    put(L, 10.0, 0.0, 0.5)
    assert cell(build(commit(g, L)), 10.0, 0.0) == 254


def _lethal_rate(top):
    """Share of 40 ground offsets across one voxel for which an object of height `top` is lethal."""
    n = 0
    for off in np.linspace(0, RES, 40, endpoint=False):
        g, L = scene()
        put(L, 10.0, 0.0, off + top - 1e-3)
        n += cell(build(commit(g, L), ground=off), 10.0, 0.0) == 254
    return n / 40


def test_lying_pedestrian_0p3_m_is_lethal_at_every_ground_offset():
    assert _lethal_rate(0.3) == 1.0


def test_kerb_0p15_m_lethal_rate_is_at_most_30_percent():
    """Known limit: a voxel stands in for the highest hit, so a 0.15 m kerb is lethal at about 25% of offsets."""
    rate = _lethal_rate(0.15)
    print(f"kerb_lethal_rate={rate}")
    assert rate <= 0.30


def test_inscribed_ring_value_253():
    g, L = scene()
    put(L, 10.0, 0.0, 0.5)
    cm = build(commit(g, L))
    assert cell(cm, 10.0 + RES, 0.0) == 253
    assert cell(cm, 10.0, 0.0 + R_INS - 0.01) == 253


def test_inflation_decays_exponentially():
    g, L = scene()
    put(L, 10.0, 0.0, 0.5)
    cm = build(commit(g, L))
    for n in (6, 7, 8):  # 1.2, 1.4, 1.6 m along +x
        d = n * RES
        want = int(252 * math.exp(-K * (d - R_INS))) if d <= R_INF else 0
        assert abs(int(cell(cm, 10.0 + d, 0.0)) - want) <= 1


def test_unknown_is_not_lethal():
    g, L = scene(unknown=True)
    cm = build(commit(g, L))
    assert (cm.cost == UNKNOWN_COST).all() and UNKNOWN_COST < 100
    assert np.isnan(cm.z_min).all() and np.isnan(cm.z_max).all()


def test_lane_layer_adds_fixed_cost_outside_corridor():
    g, L = scene()
    nx, ny, _ = g._n
    y = LO + (np.arange(ny) + 0.5) * RES
    corridor = np.tile(np.abs(y) < 2.0, (nx, 1))
    cm = build(commit(g, L), corridor=corridor)
    assert cell(cm, 5.0, 0.0) == 0 and cell(cm, 5.0, 5.0) == LANE_COST


def test_dynamic_layer_separate_from_cost():
    g, L = scene()
    commit(g, L)
    dyn = np.zeros(g._n[:2], bool)
    dyn[250, 175] = True
    cm, ref = build(g, dynamic=dyn), build(g)
    assert (cm.cost == ref.cost).all() and cm.dynamic.sum() == 1


def test_dynamic_orientation_matches_radar_layer():
    # radar_dynamic_cells is [ix, iy] (axis 0 = odom x); Costmap arrays are [row = y, col = x]
    ext = {"r0": RadarExtrinsic("r0", 2.0, 0.5, 0.5, 0.0)}
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    g, L = scene()
    commit(g, L)
    dyn = radar_dynamic_cells([RadarDetection(20.0, 0.0, 0.0, 5.0, "r0")], ext, ego, (LO, LO), RES, g._n[:2])
    ix, iy = map(int, np.argwhere(dyn)[0])
    assert ix != iy
    cm = build(g, dynamic=dyn)
    assert cm.dynamic[iy, ix] and cm.dynamic.sum() == 1
    assert cm.dynamic.shape == (g._n[1], g._n[0])


def test_cost_orientation_row_is_y_col_is_x():
    g, L = scene()
    put(L, 10.0, -5.0, 0.5)
    cm = build(commit(g, L))
    assert cm.origin == (LO, LO) and cm.res == RES
    assert cm.cost[int((-5.0 - LO) / RES), int((10.0 - LO) / RES)] == 254
    assert cm.cost[int((10.0 - LO) / RES), int((-5.0 - LO) / RES)] == 0
    assert cost_at(cm, np.array([10.1]), np.array([-4.9]))[0] == 254


def test_cost_at_matches_cell_centres():
    g, L = scene()
    put(L, 10.0, 0.0, 0.5)
    cm = build(commit(g, L))
    r, c = np.meshgrid(np.arange(150, 250, 7), np.arange(200, 300, 5), indexing="ij")
    x, y = LO + (c + 0.5) * RES, LO + (r + 0.5) * RES
    assert np.allclose(cost_at(cm, x.ravel(), y.ravel()), cm.cost[r, c].ravel())
    mid = cost_at(cm, np.array([10.1 + RES / 2]), np.array([0.1]))[0]  # between a lethal and a 253 cell
    assert 253 <= mid <= 254
    assert cost_at(cm, np.array([1e3]), np.array([0.0]))[0] == 0


def test_tunnel_roof_is_free():
    g, L = scene()
    L[:, :, int((4.0 + 1.6) / RES)] = 3.0
    assert (build(commit(g, L)).cost == 0).all()


def test_column_without_ground_uses_ego_ground_plane():
    g, L = scene()
    put(L, 10.0, 0.0, 0.5)
    put(L, 20.0, 0.0, 0.15)
    gz = np.full(g._n[:2], np.nan)
    cm = build(commit(g, L), ground=gz, ego_ground_z=0.0)
    assert cell(cm, 10.0, 0.0) == 254 and cell(cm, 20.0, 0.0) < 253


def test_height_is_above_local_ground():
    # a voxel at absolute z 1.0 over ground at 0.95 is 0.05 m above it: not an obstacle
    g, L = scene()
    put(L, 10.0, 0.0, 1.0)
    cm = build(commit(g, L), ground=0.95)
    assert cell(cm, 10.0, 0.0) < 253


def test_time_per_frame(capsys):
    g, L = scene()
    rng = np.random.default_rng(0)
    L[rng.integers(0, 400, 3000), rng.integers(0, 400, 3000), rng.integers(8, 14, 3000)] = 2.0
    commit(g, L)
    build(g)
    t = time.perf_counter()
    for _ in range(5):
        build(g)
    dt = (time.perf_counter() - t) / 5
    print(f"costmap_ms={dt * 1e3:.1f}")
    assert dt < 0.1


def test_inscribed_radius_is_half_width_plus_30cm():
    import pytest

    """D3: 1.25 m = ego half-width 0.95 + 0.3 m; r_inflate stays beyond it so the decay band is 0.25 m."""
    from hybrid_av.config import load_dataclass
    from hybrid_av.mapping.config import MappingConfig
    from hybrid_av.vehicle.params import VehicleParams

    want = VehicleParams().width / 2 + 0.3
    assert MappingConfig().r_inscribed == pytest.approx(want)
    assert load_dataclass(MappingConfig, "configs/mapping.yaml").r_inscribed == pytest.approx(want)
    assert MappingConfig().r_inflate > want


def _slope_scene(object_x=None):
    """10 deg uphill ground along x, a hit in every ground voxel; ground height known only for some columns."""
    g, L = scene()
    t10 = math.tan(math.radians(10))
    gz = np.full(g._n[:2], np.nan)
    for ix in range(int((0.0 - LO) / RES), int((22.0 - LO) / RES)):
        x = LO + (ix + 0.5) * RES
        for iy in range(int((-6.0 - LO) / RES), int((6.0 - LO) / RES)):
            put(L, x, LO + (iy + 0.5) * RES, t10 * x)
            if x < 6.0 or ix % 5 == 0:  # known near the ego, ring-like gaps further out
                gz[ix, iy] = t10 * x
    if object_x is not None:
        for dz in (0.0, 0.2):  # 0.3 m object: the top voxel centre is 0.3 above the local ground
            put(L, object_x, 0.0, t10 * object_x + 0.1 + dz)
    return commit(g, L), gz, t10


def test_slope_gaps_use_local_ground_not_flat_plane():
    g, gz, _ = _slope_scene()
    cm = build(g, ground=gz)
    ring = cm.cost[
        int((-6.0 - LO) / RES) : int((6.0 - LO) / RES), int((6.0 - LO) / RES) : int((22.0 - LO) / RES)
    ]
    assert (ring == 254).sum() == 0


def test_slope_object_still_lethal_with_gaps():
    g, gz, _ = _slope_scene(object_x=15.0)
    cm = build(g, ground=gz)
    assert cell(cm, 15.0, 0.0) == 254
