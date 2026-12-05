"""BEV costmap from the voxel grid (topics/mapping-1-online.md task 8).

Inputs `ground_z`, `plan_corridor` and `dynamic` are (nx, ny) in VoxelGrid order (axis 0 = odom x), like
`radar_dynamic_cells`. The returned `Costmap` arrays are [row = y cell, col = x cell] (the lattice's convention), so
they are the transpose of the inputs.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from hybrid_av.types import Costmap

LETHAL, INSCRIBED = 254, 253
UNKNOWN_COST = 10  # open question (M1 Risks): unknown is a low cost, not lethal
LANE_COST = 20  # fixed cost outside the plan corridor
OCC_THRESHOLD, UNKNOWN_BAND = 0.4, 0.2  # MappingConfig defaults
_EPS = 1e-6


def build_costmap(
    grid,
    ground_z,
    plan_corridor,
    dynamic,
    *,
    h_lo=0.3,
    h_hi=2.2,
    r_inscribed,
    r_inflate=1.5,
    k,
    ego_ground_z=0.0,
    stamp=0.0,
):
    """`ground_z` NaN (column without ground points) falls back to `ego_ground_z`, the ego ground plane in odom.
    `plan_corridor` bool, True inside the corridor, None = no lane layer. Height is voxel centre above ground_z.
    z_min and z_max are absolute heights in the odom frame.
    Band trade-off: a 0.3 m obstacle is lethal at every ground offset; a 0.15 m kerb is lethal at about 25% of offsets
    (the voxel overlaps the band). Overpass: an underside at 2.2 m is always lethal, 2.3 m at about 50% of offsets,
    2.4 m or higher never."""
    L = grid.log_odds()
    res, nz = grid.res, L.shape[2]
    ix0, iy0, iz0 = (
        grid._i0
    )  # shortcut: private window origin, add a public accessor when a second consumer needs it
    zc = (iz0 + np.arange(nz) + 0.5) * res
    gz = np.where(np.isnan(ground_z), ego_ground_z, ground_z)
    # occupied voxels are sparse: the height test, the band and the per-column z extent run on them only
    # flatnonzero + divmod: np.nonzero on a 3-D array is 15x slower. C order: z ascending within a column
    ox, oz = np.divmod(np.flatnonzero(L > OCC_THRESHOLD), nz)
    ox, oy = np.divmod(ox, L.shape[1])
    h = zc[oz] - gz[ox, oy]
    # a voxel counts when any part of it overlaps the band: fails on the safe side
    # shortcut: the highest hit per column is not kept, so the voxel stands in for it; exact needs per-column max z
    in_band = (h + res / 2 >= h_lo - _EPS) & (h - res / 2 <= h_hi)
    obstacle = np.zeros(gz.shape, bool)
    obstacle[ox[in_band], oy[in_band]] = True
    unknown = (np.abs(L) < UNKNOWN_BAND).all(2)

    # exact EDT; with no obstacle scipy returns garbage, so the distance is infinite
    d = distance_transform_edt(~obstacle, sampling=res) if obstacle.any() else np.full(obstacle.shape, np.inf)
    cost = np.where(d <= r_inflate, (252 * np.exp(-k * (d - r_inscribed))).astype(np.int32), 0)
    cost = np.where(d <= r_inscribed, INSCRIBED, cost)
    cost = np.where(unknown, np.maximum(cost, UNKNOWN_COST), cost)
    if plan_corridor is not None:
        cost = np.where(
            ~np.asarray(plan_corridor, bool) & (cost < INSCRIBED), np.minimum(cost + LANE_COST, 252), cost
        )
    cost = np.where(obstacle, LETHAL, cost).astype(np.uint8)

    zmin = np.full(gz.shape, np.inf)
    zmax = np.full(gz.shape, -np.inf)
    zmin[ox[::-1], oy[::-1]] = zc[oz[::-1]]  # the last assignment wins: lowest z for zmin, highest for zmax
    zmax[ox, oy] = zc[oz]
    free = ~np.isfinite(zmin)
    zmin, zmax = (
        np.where(free, gz, zmin),
        np.where(free, gz, zmax),
    )  # known column with nothing occupied: ground
    zmin, zmax = np.where(unknown, np.nan, zmin), np.where(unknown, np.nan, zmax)
    return Costmap(
        cost=cost.T.copy(),
        dynamic=np.asarray(dynamic, bool).T.copy(),
        z_min=zmin.T.astype(np.float32),
        z_max=zmax.T.astype(np.float32),
        res=res,
        origin=(ix0 * res, iy0 * res),
        stamp=stamp,
    )


def cost_at(cm, x, y):
    """Bilinear cost at odom (x, y), sampled at cell centres; outside the map and beyond the edge cells it is the
    edge value for the neighbour lookup and 0 for points outside the map."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    H, W = cm.cost.shape
    u = (x - cm.origin[0]) / cm.res - 0.5
    v = (y - cm.origin[1]) / cm.res - 0.5
    c0, r0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - c0, v - r0
    cl = lambda a, n: np.clip(a, 0, n - 1)
    c = cm.cost.astype(float)
    val = (
        c[cl(r0, H), cl(c0, W)] * (1 - fu) * (1 - fv)
        + c[cl(r0, H), cl(c0 + 1, W)] * fu * (1 - fv)
        + c[cl(r0 + 1, H), cl(c0, W)] * (1 - fu) * fv
        + c[cl(r0 + 1, H), cl(c0 + 1, W)] * fu * fv
    )
    inside = (
        (x >= cm.origin[0])
        & (x < cm.origin[0] + W * cm.res)
        & (y >= cm.origin[1])
        & (y < cm.origin[1] + H * cm.res)
    )
    return np.where(inside, val, 0.0)
