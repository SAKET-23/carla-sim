"""Synthetic LWIR thermal proxy rendered from the CARLA instance image (vision-1 V1-T5).

This is a labelled proxy, not a thermal sensor model: one temperature per train class, a warm lower third on
moving vehicles, sun-loaded road, blur and noise. Every figure made from it carries the caption "synthetic proxy"
and no detector metric is reported on it.
"""

from dataclasses import dataclass
from math import radians, sin

import numpy as np
from scipy.ndimage import gaussian_filter

from hybrid_av.perception.classes import CARLA_TAG_TO_TRAIN, TRAIN_CLASSES

WINDOW_K = (240.0, 320.0)  # fixed 16-bit range
MOVING_MPS = 0.5
_FIXED_PATTERN_SEED = 0
_ROAD, _SIDEWALK, _VEHICLE, _PERSON, _SKY = (
    TRAIN_CLASSES.index(c) for c in ("road", "sidewalk", "vehicle", "person", "sky")
)


@dataclass(frozen=True, slots=True)
class ThermalConfig:
    ambient_k: float
    pedestrian_k: float
    vehicle_body_delta_k: float
    vehicle_warm_delta_k: float
    road_sun_load_max_k: float
    sky_k: float
    blur_sigma_px: float
    noise_fixed_pattern_k: float
    noise_temporal_k: float
    fog_contrast_loss_per_density: float
    min_night_contrast: float
    size: tuple[int, int]


def class_id_from_instance(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H,W,4) BGRA -> semantic tag (R) uint8 and instance id (G + 256 B) uint16."""
    return img[..., 2].astype(np.uint8), (img[..., 1].astype(np.uint16) + 256 * img[..., 0].astype(np.uint16))


def temperature_image(
    tag: np.ndarray,
    instance: np.ndarray,
    speeds: dict[int, float],
    sun_altitude_deg: float,
    cfg: ThermalConfig,
) -> np.ndarray:
    train = CARLA_TAG_TO_TRAIN[tag]
    t = np.full(tag.shape, cfg.ambient_k, np.float32)
    sun = cfg.road_sun_load_max_k * float(np.clip(sin(radians(sun_altitude_deg)), 0.0, 1.0))
    t[(train == _ROAD) | (train == _SIDEWALK)] += sun
    t[train == _VEHICLE] += cfg.vehicle_body_delta_k
    t[train == _PERSON] = cfg.pedestrian_k
    t[train == _SKY] = cfg.sky_k
    for iid, v in speeds.items():
        if v <= MOVING_MPS:
            continue
        m = (instance == iid) & (train == _VEHICLE)
        rows = np.flatnonzero(m.any(1))
        if rows.size:
            lower = np.arange(tag.shape[0]) >= rows[0] + (2 * (rows[-1] - rows[0] + 1)) / 3.0
            t[m & lower[:, None]] += cfg.vehicle_warm_delta_k
    return t


def render_lwir(
    temp_k: np.ndarray, fog_density: float, cfg: ThermalConfig, rng: np.random.Generator
) -> np.ndarray:
    t = gaussian_filter(temp_k.astype(np.float32), cfg.blur_sigma_px)
    fixed = np.random.default_rng(_FIXED_PATTERN_SEED).normal(0.0, cfg.noise_fixed_pattern_k, t.shape)
    t = t + fixed + rng.normal(0.0, cfg.noise_temporal_k, t.shape)
    keep = 1.0 - cfg.fog_contrast_loss_per_density * fog_density
    t = t.mean() + (t - t.mean()) * keep
    lo, hi = WINDOW_K
    return (np.clip((t - lo) / (hi - lo), 0.0, 1.0) * 65535.0).round().astype(np.uint16)
