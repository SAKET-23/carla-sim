"""Inverse perspective mapping of surround cameras onto a flat-ground BEV grid (ego frame, row 0 = +x, col 0 = +y)."""

import numpy as np


def bev_from_cameras(labels: dict, mounts: dict, n: int = 200, rng: float = 50.0, fov_deg: float = 90.0):
    """labels: cam -> (H,W) uint8 map; mounts: cam -> (x, y, z, yaw rad) in base_link, pitch 0.
    Each ground cell (z = 0) is sampled from the camera that sees it closest to its optical axis; 0 where none does.
    shortcut: flat ground, so a pixel above the ground (car body) lands beyond its contact point; upgrade with depth."""
    s = 2 * rng / n
    c = rng - (np.arange(n) + 0.5) * s
    gx, gy = np.meshgrid(c, c, indexing="ij")  # gx: row -> +x, gy: col -> +y
    out, best = np.zeros((n, n), np.uint8), np.full((n, n), -np.inf)
    for cam, lab in labels.items():
        mx, my, mz, yaw = mounts[cam]
        h, w = lab.shape
        f = w / 2 / np.tan(np.radians(fov_deg) / 2)
        dx, dy = gx - mx, gy - my
        fwd, left = dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw)
        ok = fwd > 0.1
        d = np.where(ok, fwd, 1.0)
        u, v = (
            np.round(w / 2 - f * left / d - 0.5).astype(int),
            np.round(h / 2 + f * mz / d - 0.5).astype(int),
        )
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        score = np.where(
            ok, fwd / np.hypot(dx, dy).clip(1e-6), -np.inf
        )  # cos of the angle off the optical axis
        take = score > best
        out[take] = lab[v.clip(0, h - 1), u.clip(0, w - 1)][take]
        best = np.where(take, score, best)
    return out


EGO_HALF = (2.45, 1.1)  # half extent (x, y) m of the ego footprint, a 4.9 x 2.2 m box around base_link


def boxes_bev(boxes: np.ndarray, n: int = 200, rng: float = 50.0) -> np.ndarray:
    """Rasterise rotated boxes (rows x, y, l, w, yaw, id; ego frame) onto the BEV grid; later rows paint over earlier.
    A box is at least one cell, so a pedestrian never vanishes."""
    s = 2 * rng / n
    c = rng - (np.arange(n) + 0.5) * s
    gx, gy = np.meshgrid(c, c, indexing="ij")
    out = np.zeros((n, n), np.uint8)
    for x, y, ln, w, yaw, i in boxes:
        dx, dy = gx - x, gy - y
        u, v = dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw)
        out[(abs(u) <= max(ln, s) / 2) & (abs(v) <= max(w, s) / 2)] = int(i)
    return out


def clear_ego(bev: np.ndarray, rng: float = 50.0) -> np.ndarray:
    """Zero the ego footprint (our own body is not an object or ground to score)."""
    n = bev.shape[0]
    c = rng - (np.arange(n) + 0.5) * 2 * rng / n
    bev = bev.copy()
    bev[np.ix_(abs(c) <= EGO_HALF[0], abs(c) <= EGO_HALF[1])] = 0
    return bev
