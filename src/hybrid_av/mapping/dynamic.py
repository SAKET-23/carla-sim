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
    b = np.array([(t.x, t.y, t.z, t.yaw, t.length, t.width, t.height) for t in tracks])
    d = pts[:, None, :] - b[None, :, :3]  # (N, B, 3)
    c, s = np.cos(b[:, 3]), np.sin(b[:, 3])
    u = c * d[..., 0] + s * d[..., 1]
    v = -s * d[..., 0] + c * d[..., 1]
    h = b[:, 4:] / 2 + inflate
    return ((np.abs(u) <= h[:, 0]) & (np.abs(v) <= h[:, 1]) & (np.abs(d[..., 2]) <= h[:, 2])).any(1)


def radar_dynamic_cells(
    dets: Sequence[RadarDetection],
    exts: dict[str, RadarExtrinsic],
    ego: EgoState,
    grid_origin_xy,
    res: float,
    shape: tuple[int, int],
    v_min: float = 0.5,
) -> np.ndarray:
    """(H, W) bool, indexed [ix, iy] like VoxelGrid (axis 0 = odom x): cells holding a radar return whose
    ego-compensated radial speed exceeds v_min. No track is needed. Returns with unknown sensor, altitude beyond
    5 deg or height outside 0.2-2.5 m are skipped. A target crossing the line of sight (radial speed ~0) is missed."""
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
    ok = (np.abs(rr) > v_min) & (ij >= 0).all(1) & (ij < shape).all(1)
    out[ij[ok, 0], ij[ok, 1]] = True
    return out
