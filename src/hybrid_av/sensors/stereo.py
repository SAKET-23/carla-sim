"""SGBM stereo, depth decoding and pseudo-LiDAR points (vision-1 V1-T3).

Camera frame is the optical one (x right, y down, z forward). Disparity in px, depth in m, NaN is invalid.
V1-E3 (synthetic slanted ground, 960x540, f*B = 259.2): mean |disparity error| 0.15 px, mean relative depth error
0.8 % at 10-20 m and 1.6 % at 20-40 m (ratio 1.93). `SgbmParams` stay at the starting values.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from hybrid_av.sensors.calibration import Pinhole, unproject
from hybrid_av.sensors.depth import decode_carla_depth  # noqa: F401  (re-exported: the CARLA depth decoder)


@dataclass(frozen=True, slots=True)
class SgbmParams:
    block_size: int = 5
    num_disparities: int = 96
    p1_scale: int = 8
    p2_scale: int = 32
    uniqueness_ratio: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1


def disparity_sgbm(left: np.ndarray, right: np.ndarray, params: SgbmParams = SgbmParams()) -> np.ndarray:
    """(H,W) uint8 grey pair (BGR is converted) -> (H,W) float32 disparity in px, NaN where invalid."""
    left, right = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if i.ndim == 3 else i for i in (left, right))
    bs = params.block_size
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=params.num_disparities,
        blockSize=bs,
        P1=params.p1_scale * bs * bs,
        P2=params.p2_scale * bs * bs,
        disp12MaxDiff=params.disp12_max_diff,
        uniquenessRatio=params.uniqueness_ratio,
        speckleWindowSize=params.speckle_window,
        speckleRange=params.speckle_range,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    d = sgbm.compute(left, right).astype(np.float32) / 16.0
    d[d <= 0] = np.nan  # 0 px is "no match" in textureless areas (infinite depth), never valid
    return d


def disparity_to_depth(disp: np.ndarray, fx: float, baseline: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(disp > 0, fx * baseline / disp, np.nan).astype(np.float32)


def depth_to_points(depth: np.ndarray, cam: Pinhole, max_range: float) -> np.ndarray:
    """(N,3) float32 points in the camera optical frame; NaN, non-positive and > max_range depths are dropped."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth <= max_range))
    return unproject(np.stack([u, v], 1), depth[v, u], cam).astype(np.float32)


def synth_pair(depth: np.ndarray, fx: float, baseline: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Test helper: random-texture left image and the right image warped by d = fx*baseline/depth.

    The right image samples the left row at u + d (inverse warp, sub-pixel by linear interpolation), which equals a
    forward warp for a disparity that varies slowly along the row.
    """
    h, w = depth.shape
    tex = gaussian_filter(rng.normal(size=(h, w)), 0.8)
    left = np.clip(128 + 255 * (tex - tex.mean()) / (6 * tex.std()), 0, 255)
    d = fx * baseline / depth
    u = np.arange(w)
    right = np.stack([np.interp(u + d[r], u, left[r]) for r in range(h)])
    return left.round().astype(np.uint8), right.round().astype(np.uint8)


def stereo_weights(points_cam: np.ndarray, z_max: float = 60.0) -> np.ndarray:
    """(N,) float32 occupancy weight clip(1 - (Z/z_max)^2, 0, 1), Z the optical-frame depth: far stereo points count less."""
    z = np.asarray(points_cam, np.float64).reshape(-1, 3)[:, 2]
    return np.clip(1.0 - (z / z_max) ** 2, 0.0, 1.0).astype(np.float32)
