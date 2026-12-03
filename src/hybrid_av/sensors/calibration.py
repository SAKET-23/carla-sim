"""Pinhole camera model, rigid transforms and the stereo row-alignment check (vision-1 V1-T1/T2).

Camera frame is the optical one: x right, y down, z forward.
"""

from dataclasses import dataclass
from math import cos, radians, sin, tan

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPIPOLAR_FLAG_PX = 0.3
EPIPOLAR_UNIQUE_RATIO = 0.5  # best SAD must be below this fraction of the window's median SAD


@dataclass(frozen=True, slots=True)
class Pinhole:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, w: int, h: int, fov_deg: float) -> "Pinhole":
        f = w / (2.0 * tan(radians(fov_deg) / 2.0))  # square pixels, principal point at the centre
        return cls(f, f, w / 2.0, h / 2.0, w, h)


def project(pts_cam: np.ndarray, cam: Pinhole) -> tuple[np.ndarray, np.ndarray]:
    """(N,2) pixels and (N,) bool valid (in front of the camera and inside the image)."""
    p = np.asarray(pts_cam, float).reshape(-1, 3)
    z = p[:, 2]
    front = z > 1e-9
    zs = np.where(front, z, 1.0)
    uv = np.stack([cam.fx * p[:, 0] / zs + cam.cx, cam.fy * p[:, 1] / zs + cam.cy], 1)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    return uv, front & inside


def unproject(uv: np.ndarray, depth: np.ndarray, cam: Pinhole) -> np.ndarray:
    uv = np.asarray(uv, float).reshape(-1, 2)
    d = np.asarray(depth, float).reshape(-1)
    return np.stack([(uv[:, 0] - cam.cx) / cam.fx * d, (uv[:, 1] - cam.cy) / cam.fy * d, d], 1)


def transform(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 3)
    return p @ T[:3, :3].T + T[:3, 3]


def pose_matrix(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    """4x4 pose, R = Rz(yaw) Ry(pitch) Rx(roll), radians."""
    cr, sr, cp, sp, cy, sy = cos(roll), sin(roll), cos(pitch), sin(pitch), cos(yaw), sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = (x, y, z)
    return T


def _epipolar_dys(left: np.ndarray, right: np.ndarray) -> list[float]:
    """RMS vertical offset (px) of left patches matched in the right image: 15x15 patches on a 12x7 grid,
    SAD over dx in [0, 96] (right patch at x - dx) and dy in [-6, 6], dy refined by a parabola.
    Textureless patches (grey-level std < 4, e.g. sky) and non-unique matches (best SAD > EPIPOLAR_UNIQUE_RATIO x
    the window median, e.g. noisy sky) are skipped. Returns the per-patch dy of the kept patches."""
    L, R = (a.mean(2) if a.ndim == 3 else a for a in (np.asarray(left, float), np.asarray(right, float)))
    h, w = L.shape
    half, dxmax, dymax = 7, 96, 6
    xs = np.linspace(half + dxmax, w - half - 1, 12).round().astype(int)
    ys = np.linspace(half + dymax, h - half - dymax - 1, 7).round().astype(int)
    dys = []
    for y in ys:
        for x in xs:
            patch = L[y - half : y + half + 1, x - half : x + half + 1]
            if patch.std() < 4:
                continue
            region = R[y - half - dymax : y + half + dymax + 1, x - half - dxmax : x + half + 1]
            win = sliding_window_view(
                region, (15, 15)
            )  # (2*dymax+1, dxmax+1, 15, 15), window j <-> dx = dxmax - j
            sad = np.abs(win - patch).sum((2, 3))
            i, j = np.unravel_index(sad.argmin(), sad.shape)
            dy = float(i - dymax)
            if 0 < i < sad.shape[0] - 1:
                s0, s1, s2 = sad[i - 1, j], sad[i, j], sad[i + 1, j]
                den = s0 - 2 * s1 + s2
                if den > 0:
                    dy += 0.5 * (s0 - s2) / den
            if sad[i, j] > EPIPOLAR_UNIQUE_RATIO * np.median(sad):
                continue
            dys.append(dy)
    return dys


def epipolar_row_error(left: np.ndarray, right: np.ndarray) -> float:
    """RMS vertical offset (px) over the kept patches (see _epipolar_dys); NaN if none is kept. Prefer epipolar_check."""
    dys = _epipolar_dys(left, right)
    return float(np.sqrt(np.mean(np.square(dys)))) if dys else float("nan")


def epipolar_check(left: np.ndarray, right: np.ndarray) -> tuple[float, int, str]:
    """(error_px, patches_kept, verdict); verdict is "unchecked" when no patch is kept (never a pass), "flagged" above
    EPIPOLAR_FLAG_PX, else "ok"."""
    dys = _epipolar_dys(left, right)
    err, kept = (float(np.sqrt(np.mean(np.square(dys)))) if dys else float("nan")), len(dys)
    return err, kept, "unchecked" if kept == 0 else "flagged" if err > EPIPOLAR_FLAG_PX else "ok"
