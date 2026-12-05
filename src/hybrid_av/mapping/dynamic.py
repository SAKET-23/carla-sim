"""Dynamic-object handling for the grid: LiDAR points inside tracked boxes, and the radar's own moving-return layer."""

import math
from collections.abc import Sequence

import numpy as np

from hybrid_av.perception.base import RadarDetection
from hybrid_av.tracking.radar import RadarExtrinsic, compensated_range_rate, detection_to_base
from hybrid_av.types import EgoState, ObjectState

# values of configs/tracking/default.yaml (radar_max_altitude_deg, radar_min_height, radar_max_height)
_MAX_ALT, _MIN_H, _MAX_H = math.radians(5.0), 0.2, 2.5


def points_in_boxes(
    points_odom: np.ndarray, tracks: Sequence[ObjectState], inflate: float = 0.3
) -> np.ndarray:
    """(N,) bool: point inside any track box grown by `inflate` m on every side. ObjectState.z is the box centre."""
    pts = np.asarray(points_odom, np.float64).reshape(-1, 3)
    mask = np.zeros(len(pts), bool)
    if not len(pts) or not tracks:
        return mask
    for t in tracks:
        h = np.array([t.length, t.width, t.height]) / 2 + inflate
        dx, dy = pts[:, 0] - t.x, pts[:, 1] - t.y
        # bounding circle first: the oriented test runs only on the few candidates near the box
        idx = np.flatnonzero(dx * dx + dy * dy <= h[0] ** 2 + h[1] ** 2)
        if not len(idx):
            continue
        c, s = math.cos(t.yaw), math.sin(t.yaw)
        u = c * dx[idx] + s * dy[idx]
        v = -s * dx[idx] + c * dy[idx]
        inside = (np.abs(u) <= h[0]) & (np.abs(v) <= h[1]) & (np.abs(pts[idx, 2] - t.z) <= h[2])
        mask[idx[inside]] = True
    return mask


def radar_dynamic_cells(
    dets: Sequence[RadarDetection],
    exts: dict[str, RadarExtrinsic],
    ego: EgoState,
    grid_origin_xy,
    res: float,
    shape: tuple[int, int],
    v_min: float | None = None,
    sigma_rr: float = 0.25,
    k: float = 3.0,
) -> np.ndarray:
    """(H, W) bool, indexed [ix, iy] like VoxelGrid (axis 0 = odom x): cells holding a radar return whose
    ego-compensated radial speed exceeds the gate: v_min if given, else k * sigma_rr (Doppler
    sigma of configs/tracking/default.yaml, k = 3: two-sided Gaussian false alarm 0.27 % per static return). No track is needed. Returns with unknown sensor, altitude beyond
    5 deg or height outside 0.2-2.5 m are skipped. A target crossing the line of sight (radial speed ~0) is missed."""
    gate = k * sigma_rr if v_min is None else v_min
    out = np.zeros(shape, bool)
    xy, rr = [], []
    for d in dets:
        ext = exts.get(d.sensor_id)
        if ext is None or abs(d.altitude) > _MAX_ALT:
            continue
        p = detection_to_base(d, ext)
        if _MIN_H <= p[2] <= _MAX_H:
            xy.append(p[:2])
            rr.append(compensated_range_rate(d, ext, ego))
    if not xy:
        return out
    xy, rr = np.array(xy), np.array(rr)
    c, s = math.cos(ego.psi), math.sin(ego.psi)
    w = np.c_[ego.x + c * xy[:, 0] - s * xy[:, 1], ego.y + s * xy[:, 0] + c * xy[:, 1]]
    ij = np.floor((w - np.asarray(grid_origin_xy)) / res).astype(int)
    ok = (np.abs(rr) > gate) & (ij >= 0).all(1) & (ij < shape).all(1)
    out[ij[ok, 0], ij[ok, 1]] = True
    return out
