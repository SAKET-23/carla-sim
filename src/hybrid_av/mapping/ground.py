"""Ground segmentation: slope and height-step test between consecutive rings."""

from __future__ import annotations

import numpy as np

MAX_SLOPE = np.tan(np.radians(10.0))
MAX_STEP = 0.15  # m between consecutive rings in an azimuth column
SEED_BAND = 0.5  # m above the lowest point: a column's nearest point seeds ground only this low
SAME_RING_TOL = 0.05  # m above the ring's lowest point still counts as ground
AZ_BINS = 360
FALLBACK_RANGE_BIN = 1.0  # m; stands in for the ring index when `ring` is None


def segment_ground(points: np.ndarray, ring: np.ndarray | None) -> np.ndarray:
    """Bool (N,) ground mask for `points` (N, 3) in base_link.

    Per azimuth column the lowest point of each ring (or, without `ring`, of each 1 m range
    bin: grid-fit fallback) is chained outward by range; the chain stays ground while the
    slope is <= 10 deg and the step < 0.15 m. A column's nearest ring seeds it if it is
    near the cloud's lowest height. Other points are ground if within 5 cm of their ring's
    lowest point.
    shortcut: kerb or step ends the chain for the rest of the column, no re-seeding past it.
    """
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=bool)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    rng = np.hypot(x, y)
    col = ((np.arctan2(y, x) + np.pi) / (2 * np.pi) * AZ_BINS).astype(np.int64) % AZ_BINS
    cell = (
        np.asarray(ring, dtype=np.int64) if ring is not None else (rng / FALLBACK_RANGE_BIN).astype(np.int64)
    )
    ncell = cell.max() + 1
    key = col * ncell + cell
    # representative = lowest point per (column, ring)
    order = np.lexsort((z, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    rep = order[first]
    # sort reps by column then range
    o = np.lexsort((rng[rep], col[rep]))
    rep = rep[o]
    c, r, h = col[rep], rng[rep], z[rep]
    new_col = np.r_[True, c[1:] != c[:-1]]
    dr = np.maximum(np.diff(r, prepend=r[0]), 1e-6)
    dz = np.diff(h, prepend=h[0])
    ok = (np.round(np.abs(dz), 6) < MAX_STEP) & (np.round(np.abs(dz) / dr, 6) <= round(MAX_SLOPE, 6))
    seed = new_col & (h < z.min() + SEED_BAND)
    # a rep is ground when it is a seed or all pairs since its column's seed are ok
    bad = np.cumsum(~ok & ~new_col)
    start = np.maximum.accumulate(np.where(new_col, np.arange(len(c)), 0))
    chain_ok = bad == bad[start]
    seeded = seed[start]
    rep_ground = seeded & chain_ok
    # map back: points are ground if their (column, ring) rep is ground and they are low
    rep_k = key[rep]
    sk = np.argsort(rep_k)
    j = sk[np.searchsorted(rep_k[sk], key)]
    return rep_ground[j] & (z <= h[j] + SAME_RING_TOL)
