"""The mapping chain (ground, grid update, costmap) is bit-identical to the pre-R5 reference outputs in data/chain_ref.npz.

Regenerate only on an intended behaviour change: `uv run python tests/mapping/test_chain_equality.py`."""

from pathlib import Path

import numpy as np

from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.ground import segment_ground
from hybrid_av.mapping.voxel_grid import VoxelGrid

REF = Path(__file__).parent / "data" / "chain_ref.npz"
Z_S = 1.9  # sensor height; ground at z = 0 in base_link


def _scan(rng, n_az=720, n_ring=32):
    """Sensor-frame cloud: rings of a flat floor, a wall at x = 14 and a 1 m box at (7, 2); sensor at the origin."""
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    el = np.radians(np.linspace(-24, 2, n_ring))
    A, E = np.meshgrid(az, el)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    ring = np.repeat(np.arange(n_ring), n_az)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(d[:, 2] < 0, -Z_S / d[:, 2], np.inf)
        t_wall = np.where(d[:, 0] > 0, 14.0 / d[:, 0], np.inf)
        tb = np.where(d[:, 0] > 0, 6.5 / d[:, 0], np.inf)
        yb, zb = d[:, 1] * tb, d[:, 2] * tb + Z_S
        t_box = np.where((np.abs(yb - 2.0) < 0.5) & (zb > 0) & (zb < 1.0), tb, np.inf)
    t = np.minimum.reduce([t_floor, t_wall, t_box])
    ok = np.isfinite(t) & (t < 60.0)
    p = d[ok] * (t[ok] + rng.normal(0, 0.02, ok.sum()))[:, None] + [0, 0, Z_S]
    return p, ring[ok]


def run_chain():
    rng = np.random.default_rng(7)
    g = VoxelGrid(size_xyz=(40.0, 40.0, 6.4))
    n = g._n[:2]
    out = {}
    for i in range(3):
        p, ring = _scan(rng)
        ego = np.array([float(i), 0.0, 0.0])
        gm = segment_ground(p, ring)
        out[f"ground{i}"] = gm
        g.scroll(ego)
        g.update(p + ego, ego + [0, 0, Z_S], hit_mask=~gm if i else None)
        out[f"ground_nofb{i}"] = segment_ground(p, None)
    gz = np.full(n, np.nan)
    gz[::3, ::2] = 0.0
    cm = build_costmap(g, gz, None, np.zeros(n, bool), r_inscribed=1.0, k=3.0)
    out.update(L=g.log_odds(), cost=cm.cost, z_min=cm.z_min, z_max=cm.z_max)
    return out


def test_chain_bit_identical_to_reference():
    ref, now = np.load(REF), run_chain()
    assert set(ref.files) == set(now)
    for k in ref.files:
        assert np.array_equal(ref[k], now[k], equal_nan=True), k


if __name__ == "__main__":
    np.savez_compressed(REF, **run_chain())
