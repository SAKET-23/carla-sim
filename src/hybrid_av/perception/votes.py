"""Camera and thermal class votes for tracked boxes (vision-2 / tracking.md class votes).

A vote is the fraction of a box's image footprint that looks like a class group; NaN means no evidence (no pixels).
"""

import cv2
import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.sensors.calibration import Pinhole, transform
from hybrid_av.types import ObjectClass

VOTE_CLASSES = (ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.PEDESTRIAN, ObjectClass.CYCLIST)
_PERSON = np.array([False, False, True, True])
_VEHICLE_ID, _PERSON_ID = 2, 3  # TRAIN_CLASSES indices "vehicle" and "person"


def _hull_mask(box: Box3D, cam: Pinhole, T_cam_base: np.ndarray) -> tuple[np.ndarray, float]:
    """(H,W) bool mask of the projected box hull and the camera depth of the box's nearest corner."""
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    sx, sy, sz = (np.array([-1.0, 1.0]) * h / 2 for h in (box.length, box.width, box.height))
    corners = np.array([(a, b, d) for a in sx for b in sy for d in sz])
    pts = np.stack(
        [
            box.x + c * corners[:, 0] - s * corners[:, 1],
            box.y + s * corners[:, 0] + c * corners[:, 1],
            box.z + corners[:, 2],
        ],
        1,
    )
    p = transform(pts, T_cam_base)
    p = p[
        p[:, 2] > 0.1
    ]  # corners behind the camera are dropped (shortcut: a box straddling the image plane is clipped)
    mask = np.zeros((cam.height, cam.width), np.uint8)
    if len(p):
        uv = np.stack([cam.fx * p[:, 0] / p[:, 2] + cam.cx, cam.fy * p[:, 1] / p[:, 2] + cam.cy], 1)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.clip(uv, -1e4, 1e4).round().astype(np.int32)), 1)
    return mask.astype(bool), float(p[:, 2].min()) if len(p) else np.inf


def box_votes(
    box: Box3D,
    ids: np.ndarray,
    cam: Pinhole,
    T_cam_base: np.ndarray,
    depth: np.ndarray | None = None,
    k: int = 8,
) -> np.ndarray:
    """(K,) float32 fraction of hull pixels per class id; with depth, pixels > 1 m nearer than the box's nearest face
    are ignored. All NaN when no pixel is left."""
    m, z0 = _hull_mask(box, cam, T_cam_base)
    if depth is not None:
        m &= ~(depth < z0 - 1.0)
    n = int(m.sum())
    if n == 0:
        return np.full(k, np.nan, np.float32)
    return (np.bincount(ids[m], minlength=256)[:k] / n).astype(np.float32)


def thermal_vote(
    box: Box3D, thermal: np.ndarray, cam: Pinhole, T_cam_base: np.ndarray, threshold: int
) -> float:
    """Fraction of box pixels above threshold in the thermal image (cam is the thermal camera); NaN with no pixels."""
    m, _ = _hull_mask(box, cam, T_cam_base)
    return float((thermal[m] > threshold).mean()) if m.any() else float("nan")


def vote_triplet(kv: np.ndarray, thermal: float = float("nan")) -> np.ndarray:
    """(vote_vehicle, vote_person, vote_thermal) from a box_votes vector."""
    return np.array([kv[_VEHICLE_ID], kv[_PERSON_ID], thermal], np.float32)


def vote_posterior(post: np.ndarray, vote: np.ndarray, eps: float, floor: float) -> np.ndarray:
    """Update the posterior over VOTE_CLASSES with (vehicle, person, thermal) votes in order; NaN entries are skipped."""
    post = np.asarray(post, float).copy()
    for v, person_group in zip(vote, (False, True, True), strict=True):
        if np.isnan(v):
            continue
        g = _PERSON if person_group else ~_PERSON
        post *= np.where(g, eps + (1 - eps) * v, eps + (1 - eps) * (1 - v))
        post /= post.sum()
    post = np.maximum(post, floor)
    return post / post.sum()
