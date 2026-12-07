"""Ground segmentation: slope and height-step test between consecutive rings."""

from __future__ import annotations

import numpy as np

MAX_SLOPE = np.tan(np.radians(10.0))
MAX_STEP = 0.15  # m rise allowed regardless of range gap
SEED_BAND = (
    0.5  # m: a rep seeds ground within this of its sector's lowest nearest-ring rep (plus slope * range gap)
)
SEED_SECTORS = (
    18  # azimuth sectors (20 deg) with their own seed height, so a hill does not seed from far away
)
SAME_RING_TOL = 0.05  # m above the ring's lowest point still counts as ground
KERB_STEP = 0.2  # m: largest step that re-acquires ground after an obstacle
AZ_BINS = 360
BIN_RAD = 2 * np.pi / AZ_BINS
FALLBACK_RANGE_BIN = 1.0  # m; stands in for the ring index when `ring` is None


def segment_ground(points: np.ndarray, ring: np.ndarray | None) -> np.ndarray:
    """Bool (N,) ground mask for `points` (N, 3) in base_link.

    Per azimuth column the lowest point of each ring (or, without `ring`, of each 1 m range
    bin: grid-fit fallback) is chained outward by range. A rep is ground if it is within
    max(0.15 m, tan(10 deg) * range gap) of the last ground rep of its column; after a
    non-ground rep only a kerb-sized step (<= 0.2 m) re-acquires ground, so an object's top
    never does. The first ground rep of a column must be near the lowest nearest-ring rep of its 20 deg sector
    (local seed: valid on a hill, where the cloud's global lowest point is far behind). Other points are ground if
    within 5 cm (plus one azimuth bin of slope) of their ring's lowest point.
    """
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=bool)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    rng = np.hypot(x, y)
    # round before flooring: a LiDAR whose azimuth step equals the bin width sits on the bin edges, where 1-ulp
    # differences in arctan2 (libm, platform) would otherwise move a point to the neighbouring column
    col = np.floor(np.round((np.arctan2(y, x) + np.pi) / (2 * np.pi) * AZ_BINS, 6)).astype(np.int64) % AZ_BINS
    cell = (
        np.asarray(ring, dtype=np.int64) if ring is not None else (rng / FALLBACK_RANGE_BIN).astype(np.int64)
    )
    ncell = cell.max() + 1
    key = col * ncell + cell
    # representative = lowest point per (column, ring); a stable sort of a small-int key keeps the first of equal heights
    order = np.argsort(key.astype(np.uint16) if key.max() < 65536 else key, kind="stable")
    ks, zs = key[order], z[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    is_min = zs == np.minimum.reduceat(zs, starts)[gid]
    rep = order[np.flatnonzero(is_min)[np.searchsorted(gid[is_min], np.arange(len(starts)))]]
    # sort reps by column then range
    o = np.lexsort((rng[rep], col[rep]))
    rep = rep[o]
    c, r, h = col[rep], rng[rep], z[rep]
    new_col = np.r_[True, c[1:] != c[:-1]]
    start = np.maximum.accumulate(np.where(new_col, np.arange(len(c)), 0))
    rank = np.arange(len(c)) - start
    ncol = int(new_col.sum())
    colid = np.cumsum(new_col) - 1
    H = np.full((ncol, rank.max() + 1), np.nan)
    R = np.full_like(H, np.nan)
    H[colid, rank], R[colid, rank] = h, r
    # local seed per sector: lowest nearest-ring rep and the sector's mean nearest-ring range
    sec = (c[new_col] * SEED_SECTORS // AZ_BINS)[:ncol]
    r0, h0 = R[:, 0], H[:, 0]
    ref_h = np.full(SEED_SECTORS, np.inf)
    np.minimum.at(ref_h, sec, h0)
    ref_r = np.bincount(sec, r0, SEED_SECTORS) / np.maximum(np.bincount(sec, minlength=SEED_SECTORS), 1)
    ref_h, ref_r = ref_h[sec], ref_r[sec]
    g = np.zeros(H.shape, dtype=bool)
    last_h = np.full(ncol, np.nan)  # height and range of the last ground rep per column
    last_r = np.full(ncol, np.nan)
    prev_g = np.ones(ncol, dtype=bool)
    for k in range(H.shape[1]):
        hk, rk = H[:, k], R[:, k]
        dz = np.round(np.abs(hk - last_h), 6)
        # one azimuth bin of slack: two reps in a bin are up to rk * bin_width apart sideways
        allowed = np.round(MAX_SLOPE * (rk - last_r + rk * BIN_RAD), 6)
        near = (dz < MAX_STEP) | ((dz <= allowed) & (prev_g | (dz <= KERB_STEP)))
        # a column without ground yet is seeded by a rep near its sector's lowest nearest-ring height
        seed = hk < ref_h + SEED_BAND + MAX_SLOPE * np.abs(rk - ref_r)
        gk = np.where(np.isnan(last_h), seed, near) & ~np.isnan(hk)
        g[:, k] = gk
        prev_g = gk | np.isnan(hk)
        last_h = np.where(gk, hk, last_h)
        last_r = np.where(gk, rk, last_r)
    rep_ground = g[colid, rank]
    # map back: points are ground if their (column, ring) rep is ground and they are low
    slot = np.empty(key.max() + 1, np.int64)
    slot[key[rep]] = np.arange(len(rep))
    j = slot[key]
    return rep_ground[j] & (
        z <= h[j] + SAME_RING_TOL + MAX_SLOPE * rng * BIN_RAD
    )  # + one azimuth bin of slope
