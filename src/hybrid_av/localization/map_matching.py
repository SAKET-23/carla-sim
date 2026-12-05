"""Scan-to-map registration (GICP / ICP) with an acceptance gate; numpy + scipy only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from hybrid_av.mapping.ground import segment_ground
from hybrid_av.mapping.offline import voxel_downsample

VOXEL = 0.4
DEGENERATE_RATIO = 0.02  # min/max eigenvalue of the translation Hessian block (corridor, tunnel)
INLIER_DIST = 0.5  # m, fitness = fraction of scan points this close to the map after registering
MAX_CORR = (3.0, 1.5, 1.0)  # correspondence gate per stage, metres
ITERS = 20


@dataclass(frozen=True)
class MatchResult:
    T: np.ndarray  # 4x4 map <- scan
    cov: np.ndarray  # 6x6, sigma^2 (J^T J)^-1, inflated
    fitness: float
    degenerate: bool  # eigenvalue ratio of the Hessian below threshold (corridor, tunnel)


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(v.shape[:-1])
    return np.stack(
        [z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1
    ).reshape(*v.shape[:-1], 3, 3)


def _exp_so3(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    K = _skew(w)
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def _covs(pts: np.ndarray, k: int = 10, eps: float = 1e-3) -> np.ndarray:
    """Per-point covariance of a plane: variance eps along the local normal, 1 in the plane."""
    _, nn = cKDTree(pts).query(pts, k=min(k, len(pts)))
    q = pts[nn] - pts[nn].mean(1, keepdims=True)
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))  # ascending: column 0 is the normal
    return (V * np.array([eps, 1.0, 1.0])) @ np.swapaxes(V, 1, 2)


def register_scan(
    scan: np.ndarray, map_crop: np.ndarray, T0: np.ndarray, method: Literal["icp", "gicp"] = "gicp"
) -> MatchResult:
    src = voxel_downsample(np.asarray(scan, np.float32), VOXEL)[:, :3].astype(np.float64)
    dst = voxel_downsample(np.asarray(map_crop, np.float32), VOXEL)[:, :3].astype(np.float64)
    tree = cKDTree(dst)
    Cs = _covs(src) if method == "gicp" else np.broadcast_to(np.eye(3), (len(src), 3, 3))
    Cd = _covs(dst) if method == "gicp" else np.broadcast_to(np.eye(3), (len(dst), 3, 3))
    R, t = T0[:3, :3].copy(), T0[:3, 3].copy()
    H = np.eye(6)
    for gate in MAX_CORR:
        for _ in range(ITERS):
            p = src @ R.T + t
            d, j = tree.query(p, distance_upper_bound=gate)
            ok = np.isfinite(d)
            if ok.sum() < 20:
                break
            p, b = p[ok], dst[j[ok]]
            M = np.linalg.inv(Cd[j[ok]] + R @ Cs[ok] @ R.T)
            r = p - b
            J = np.concatenate([-_skew(p), np.broadcast_to(np.eye(3), (len(p), 3, 3))], -1)  # (n, 3, 6)
            MJ = M @ J
            H = np.einsum("nai,naj->ij", J, MJ)
            dx = np.linalg.solve(H + 1e-9 * np.eye(6), -np.einsum("nai,na->i", MJ, r))
            dR = _exp_so3(dx[:3])
            R, t = dR @ R, dR @ t + dx[3:]
            if np.linalg.norm(dx) < 1e-6:
                break
    p = src @ R.T + t
    d, _ = tree.query(p)
    # fitness and rmse on non-ground scan points only: lining up the ground alone must not pass the gate
    g = segment_ground(src, None)
    # far ground leaks past the segmenter's range bins: also drop anything within 0.3 m of the ground level
    d = d[~g & (src[:, 2] > (np.median(src[g, 2]) if g.any() else -np.inf) + 0.3)]
    fitness = float((d < INLIER_DIST).mean()) if len(d) else 0.0
    rmse = float(np.sqrt(np.mean(d[d < INLIER_DIST] ** 2))) if (d < INLIER_DIST).any() else INLIER_DIST
    ev = np.linalg.eigvalsh(H[3:, 3:])
    degenerate = bool(ev[0] / ev[-1] < DEGENERATE_RATIO)
    cov = max(rmse, 0.05) ** 2 / max(fitness, 0.05) * np.linalg.inv(H + 1e-9 * np.eye(6))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return MatchResult(T, cov, fitness, degenerate)


def accept_match(res: MatchResult, min_fitness: float = 0.5) -> bool:
    return not res.degenerate and res.fitness >= min_fitness
