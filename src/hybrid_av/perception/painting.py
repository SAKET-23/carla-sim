"""PointPainting (vision-2 V2-T1): camera class scores appended to LiDAR points.

Painted row layout: x, y, z, intensity, K class scores, painted flag (N, 4 + K + 1) float32. Points behind the
camera, outside the image, with NaN scores, or failing the optional depth gate keep zero scores and flag 0.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from hybrid_av.perception.base import GtSegmenter
from hybrid_av.perception.classes import TRAIN_CLASSES
from hybrid_av.sensors.calibration import Pinhole, project, transform

SKY_DEPTH = 100.0  # depth beyond this is sky / no return: the point is not gated


def one_hot_scores(ids: np.ndarray, k: int) -> np.ndarray:
    """(H,W) uint8 ids -> (H,W,K) float16 one-hot; ids >= k (incl. the ignore id 255) give zeros."""
    return (ids[..., None] == np.arange(k)).astype(np.float16)


def paint_points(
    points: np.ndarray,
    scores: np.ndarray,
    cam: Pinhole,
    T_cam_base: np.ndarray,
    depth: np.ndarray | None = None,
    depth_tol: float = 1.0,
    calib: tuple[float, float] | None = None,
) -> np.ndarray:
    """(N,>=4) base_link points + (h,w,K) scores -> (N, 4+K+1) float32; scores are resized (bilinear) to the image.

    calib=(deg, m): expected extrinsic error. Points closer to a class boundary than the reprojection error it causes
    (fx*tan(deg) + fx*m/depth px) are uncertain and keep zero scores and flag 0 (the paint-dropout convention).
    """
    n, k = len(points), scores.shape[2]
    out = np.zeros((n, 4 + k + 1), np.float32)
    out[:, :4] = points[:, :4]
    if (scores.shape[0], scores.shape[1]) != (cam.height, cam.width):
        scores = cv2.resize(
            scores.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_LINEAR
        )
    p_cam = transform(points[:, :3], T_cam_base)
    uv, ok = project(p_cam, cam)
    u, v = uv[ok].astype(int).T  # nearest pixel (floor)
    sel = np.flatnonzero(ok)
    s = scores[v, u].astype(np.float32)
    keep = ~np.isnan(s).any(1)
    if depth is not None:
        d = depth[v, u]
        seen = np.isfinite(d) & (d <= SKY_DEPTH)
        keep &= ~seen | (np.abs(d - p_cam[sel, 2]) <= depth_tol)
    if calib is not None:
        lab = np.where(scores.max(2) > 0, scores.argmax(2), -1)
        edge = np.zeros(lab.shape, bool)
        edge[:-1] |= lab[:-1] != lab[1:]
        edge[1:] |= lab[:-1] != lab[1:]
        edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        edge[:, 1:] |= lab[:, :-1] != lab[:, 1:]
        margin = cam.fx * (np.tan(np.radians(calib[0])) + calib[1] / p_cam[sel, 2])
        keep &= distance_transform_edt(~edge)[v, u] > margin
    out[sel[keep], 4 : 4 + k] = s[keep]
    out[sel[keep], -1] = 1.0
    return out


def drop_paint(points: np.ndarray, p: float, rng: np.random.Generator, k: int = 8) -> np.ndarray:
    """Frame-level paint dropout: with probability p zero the k scores and the flag (columns 4..4+k)."""
    if rng.random() >= p:
        return points
    out = points.copy()
    out[:, 4 : 4 + k + 1] = 0.0
    return out


def paint_with_mode(mode: str, points, image, segmenter, cam, T_cam_base, depth=None) -> np.ndarray:
    """mode none (points unchanged) | onehot (segmenter ids) | scores (segmenter.scores) | oracle (CARLA tags in image)."""
    k = len(TRAIN_CLASSES)
    if mode == "none":
        return points
    if mode == "onehot":
        scores = one_hot_scores(segmenter(image), len(segmenter.classes))
    elif mode == "scores":
        scores = segmenter.scores(image)
    elif mode == "oracle":
        scores = one_hot_scores(GtSegmenter()(image), k)
    else:
        raise ValueError(f"unknown paint mode {mode!r}")
    return paint_points(points, scores, cam, T_cam_base, depth)
