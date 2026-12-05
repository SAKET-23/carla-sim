"""Offline map building: accumulate scans with poses, voxel downsample, and map-quality metrics (Chamfer, IoU)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree


def accumulate(
    scans: Iterable[np.ndarray],
    poses: Sequence[np.ndarray],
    keep: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """(M, 4) map-frame cloud. scans (N, 4) x y z intensity in the sensor frame, poses 4x4 sensor-to-map;
    keep(i, points_map) returns a bool mask over scan i's map-frame points."""
    out = []
    for i, (s, T) in enumerate(zip(scans, poses, strict=True)):
        s = np.asarray(s, np.float64).reshape(-1, 4)
        T = np.asarray(T, np.float64)
        p = np.c_[s[:, :3] @ T[:3, :3].T + T[:3, 3], s[:, 3]]
        out.append(p if keep is None else p[np.asarray(keep(i, p), bool)])
    return np.vstack(out) if out else np.zeros((0, 4))


def voxel_downsample(points: np.ndarray, res: float = 0.2) -> np.ndarray:
    """One point per voxel: centroid of xyz, mean of the remaining columns. Output is voxel-key sorted (deterministic)."""
    p = np.asarray(points, np.float64)
    if not len(p):
        return p.reshape(0, p.shape[-1] if p.ndim == 2 else 4)
    key = np.floor(p[:, :3] / res).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    cnt = np.bincount(inv, minlength=n)
    return np.stack([np.bincount(inv, p[:, c], n) / cnt for c in range(p.shape[1])], axis=1)


def chamfer(a: np.ndarray, b: np.ndarray, *, directed: bool = False) -> float:
    """Mean of the two directed mean nearest-neighbour distances (a to b only if `directed`)."""
    a, b = np.asarray(a)[:, :3], np.asarray(b)[:, :3]
    ab = cKDTree(b).query(a)[0].mean()
    return float(ab if directed else (ab + cKDTree(a).query(b)[0].mean()) / 2)


def occupancy_iou(a: np.ndarray, b: np.ndarray, res: float = 0.2) -> float:
    """Intersection over union of the occupied-voxel sets."""

    def vox(p):
        return set(map(tuple, np.floor(np.asarray(p)[:, :3] / res).astype(np.int64)))

    va, vb = vox(a), vox(b)
    return len(va & vb) / len(va | vb) if va | vb else 1.0


def umeyama_se3_align(est_poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """4x4 rigid transform (no scale) taking estimated positions onto ground truth. Inputs (N, 3) or (N, 4, 4)."""
    e, g = (np.asarray(x, np.float64) for x in (est_poses, gt_poses))
    e = e[:, :3, 3] if e.ndim == 3 else e
    g = g[:, :3, 3] if g.ndim == 3 else g
    me, mg = e.mean(0), g.mean(0)
    U, _, Vt = np.linalg.svd((g - mg).T @ (e - me))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mg - R @ me
    return T
