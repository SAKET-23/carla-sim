"""Pure cores of stereo_node and thermal_node (no rclpy)."""

import cv2
import numpy as np

from hybrid_av.sensors.calibration import Pinhole
from hybrid_av.sensors.stereo import depth_to_points, disparity_sgbm, disparity_to_depth
from hybrid_av.sensors.thermal import (
    ThermalConfig,
    class_id_from_instance,
    render_lwir,
    temperature_image,
)

STEREO_SIZE = (960, 540)  # (w, h): the pair is resized here before SGBM


def image_array(data, h: int, w: int) -> np.ndarray:
    """Raw Image.data -> (H,W,C) uint8 (C = 1, 3 or 4)."""
    return np.frombuffer(data, np.uint8).reshape(h, w, -1)


def stereo_cloud(left, right, fx: float, baseline: float, max_range: float) -> tuple[np.ndarray, np.ndarray]:
    """Pair (any size) -> (depth (540,960) float32 m, NaN invalid; points (N,3) optical frame). fx is for 960 px width."""
    w, h = STEREO_SIZE
    rs = lambda i: cv2.resize(i[..., :3] if i.ndim == 3 else i, STEREO_SIZE, interpolation=cv2.INTER_AREA)
    depth = disparity_to_depth(disparity_sgbm(rs(left), rs(right)), fx, baseline)
    return depth, depth_to_points(depth, Pinhole(fx, fx, w / 2, h / 2, w, h), max_range)


def thermal_frame(
    instance_bgra, speeds, sun_altitude_deg, fog_density, cfg: ThermalConfig, rng
) -> np.ndarray:
    """(H,W,4) BGRA instance image -> (360,640) uint16 LWIR proxy (nearest-neighbour resize keeps ids intact)."""
    small = cv2.resize(instance_bgra, tuple(cfg.size), interpolation=cv2.INTER_NEAREST)
    tag, inst = class_id_from_instance(small)
    return render_lwir(temperature_image(tag, inst, speeds, sun_altitude_deg, cfg), fog_density, cfg, rng)
