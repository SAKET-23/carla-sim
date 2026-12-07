"""mapping_node core: scan -> grid -> costmap/dynamic/voxels, occupancy scaling, fleet crop in odom."""

from pathlib import Path

import numpy as np
import pytest
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.mapping_core import MappingCore, map_to_odom_points

from hybrid_av.config import load_dataclass
from hybrid_av.mapping.config import MappingConfig
from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.ground import segment_ground
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.types import EgoState

SMALL = MappingConfig(size_xyz=(40.0, 40.0, 6.4))
MOUNT = (0.0, 0.0, 1.9)
EGO = EgoState(t=0.0, x=0.0, y=0.0, psi=0.0, vx=0.0, vy=0.0, r=0.0)


def _scan(n=90):
    """Base-link cloud: flat floor and a 1 m high wall at x = 8 (sensor 1.9 m above the ground)."""
    r = np.linspace(2.0, 15.0, n)
    floor = np.c_[r, np.zeros(n), np.zeros(n)]
    wy, wz = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(0.3, 1.0, 5))
    wall = np.c_[np.full(wy.size, 8.0), wy.ravel(), wz.ravel()]
    return np.vstack([floor, wall]).astype(np.float32)


def _core():
    return MappingCore(SMALL, MOUNT, {})


def test_costmap_scaling_and_unknown():
    cost = np.array([[254, 253, 127, 0, 10]], np.uint8)
    zmin = np.array([[0.0, 0.0, 0.0, 0.0, np.nan]], np.float32)
    out = C.occupancy_data(cost, zmin)
    assert out.dtype == np.int8 and out.tolist() == [[100, 100, 50, 0, -1]]


def test_mapping_node_replays_bag_to_costmap():
    # the node path (core on a cloud) equals the library chain, then the 0..254 -> 0..100 scaling
    pts, core = _scan(), _core()
    got = core.step(pts, EGO, [], [], stamp=1.0)
    g = VoxelGrid(size_xyz=SMALL.size_xyz)
    p = pts.astype(np.float64)
    gm = segment_ground(p, None)
    g.scroll(np.zeros(3))
    g.update(p, np.array(MOUNT), hit_mask=~gm)
    gz = np.full(g._n[:2], np.nan)
    ix = np.floor(p[gm, 0] / g.res).astype(int) - g._i0[0]
    iy = np.floor(p[gm, 1] / g.res).astype(int) - g._i0[1]
    ok = (ix >= 0) & (ix < g._n[0]) & (iy >= 0) & (iy < g._n[1])
    s, n = np.zeros(g._n[:2]), np.zeros(g._n[:2])
    np.add.at(s, (ix[ok], iy[ok]), p[gm, 2][ok])
    np.add.at(n, (ix[ok], iy[ok]), 1)
    gz[n > 0] = s[n > 0] / n[n > 0]
    ref = build_costmap(g, gz, None, np.zeros(g._n[:2], bool), h_lo=SMALL.h_lo, h_hi=SMALL.h_hi,
                        r_inscribed=SMALL.r_inscribed, r_inflate=SMALL.r_inflate, k=SMALL.k, stamp=1.0)  # fmt: skip
    np.testing.assert_array_equal(got.costmap.cost, ref.cost)
    np.testing.assert_array_equal(C.occupancy_data(got.costmap.cost, got.costmap.z_min),
                                  C.occupancy_data(ref.cost, ref.z_min))  # fmt: skip
    assert (got.costmap.cost == 254).any()  # the wall is lethal


def test_grid_origin_follows_ego():
    core = _core()
    a = core.step(_scan(), EGO, [], [], stamp=0.0).costmap.origin
    ego = EgoState(t=1.0, x=12.0, y=-6.0, psi=0.0, vx=0.0, vy=0.0, r=0.0)
    b = core.step(_scan(), ego, [], [], stamp=1.0).costmap.origin
    assert b[0] - a[0] == pytest.approx(12.0, abs=0.2) and b[1] - a[1] == pytest.approx(-6.0, abs=0.2)


def _cell(core, cm, x, y):
    return cm.cost[int((y - cm.origin[1]) / cm.res), int((x - cm.origin[0]) / cm.res)]


def test_fleet_crop_uses_current_map_to_odom():
    core = _core()
    wall_map = np.array([[10.0, y, 0.6] for y in np.linspace(-1, 1, 11)])
    out = core.step(np.zeros((0, 4), np.float32), EGO, [], [], stamp=0.0, fleet_map=wall_map,
                    map_to_odom=(2.0, 0.0, 0.0))  # fmt: skip
    assert _cell(core, out.costmap, 8.0, 0.0) == 254  # map x 10 is odom x 8
    assert _cell(core, out.costmap, 10.0, 0.0) != 254


def test_fleet_crop_after_map_odom_jump():
    core = _core()
    wall_map = np.array([[10.0, y, 0.6] for y in np.linspace(-1, 1, 11)])
    kw = {"fleet_map": wall_map}
    core.step(np.zeros((0, 4), np.float32), EGO, [], [], stamp=0.0, map_to_odom=(2.0, 0.0, 0.0), **kw)
    out = core.step(np.zeros((0, 4), np.float32), EGO, [], [], stamp=0.1, map_to_odom=(4.0, 0.0, 0.0), **kw)
    assert _cell(core, out.costmap, 6.0, 0.0) == 254  # follows the 2 m step in the next cycle


def test_map_to_odom_points_rotation():
    p = map_to_odom_points(np.array([[1.0, 1.0, 0.5]]), (1.0, 0.0, np.pi / 2))
    np.testing.assert_allclose(p, [[1.0, 0.0, 0.5]], atol=1e-9)  # R(-90deg) (0, 1) = (1, 0)


def test_voxels_are_occupied_centres():
    core = _core()
    out = core.step(_scan(), EGO, [], [], stamp=0.0)
    assert out.voxels.shape[1] == 3 and len(out.voxels) > 0
    assert abs(out.voxels[:, 0].max() - 8.0) < 0.3


def test_default_config_file_loads():
    assert (
        load_dataclass(MappingConfig, Path(__file__).resolve().parents[4] / "configs/mapping.yaml").res == 0.2
    )
