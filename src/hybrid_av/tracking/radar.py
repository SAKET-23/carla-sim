"""Radar detection geometry and ego-motion compensation (tracking-fusion.md §4)."""

import math
from dataclasses import dataclass

import numpy as np

from hybrid_av.perception.base import RadarDetection
from hybrid_av.types import EgoState


@dataclass(frozen=True, slots=True)
class RadarExtrinsic:
    sensor_id: str
    x: float
    y: float
    z: float
    yaw: float  # in base_link


def detection_to_base(det: RadarDetection, ext: RadarExtrinsic) -> np.ndarray:
    """(3,) detection position in base_link."""
    ca = math.cos(det.altitude)
    a = ext.yaw + det.azimuth
    return np.array(
        [
            ext.x + det.depth * ca * math.cos(a),
            ext.y + det.depth * ca * math.sin(a),
            ext.z + det.depth * math.sin(det.altitude),
        ]
    )


def sensor_velocity_base(ext: RadarExtrinsic, ego: EgoState) -> np.ndarray:
    """(2,) velocity of the sensor in base_link."""
    return np.array([ego.vx - ego.r * ext.y, ego.vy + ego.r * ext.x])


def compensated_range_rate(det: RadarDetection, ext: RadarExtrinsic, ego: EgoState) -> float:
    """Target's own horizontal radial speed, with the ego's motion removed."""
    a = ext.yaw + det.azimuth
    u = np.array([math.cos(a), math.sin(a)])
    return float(det.velocity / math.cos(det.altitude) + sensor_velocity_base(ext, ego) @ u)


def _los7(x: np.ndarray, sensor_xy: np.ndarray) -> tuple[np.ndarray, float]:
    d = x[:2] - sensor_xy
    rho = float(np.hypot(*d))
    if rho < 0.5:
        raise ValueError(f"track {rho:.2f} m from the radar; cannot be associated")
    return d, rho


def radar_h7(x: np.ndarray, sensor_xy: np.ndarray) -> float:
    """Range rate (away positive) of the 7-state: v cos(psi - theta), theta = bearing sensor to track."""
    d, _ = _los7(x, sensor_xy)
    return float(x[3] * math.cos(x[4] - math.atan2(d[1], d[0])))


def radar_jacobian7(x: np.ndarray, sensor_xy: np.ndarray) -> np.ndarray:
    """(1, 7) analytic Jacobian of `radar_h7`."""
    d, rho = _los7(x, sensor_xy)
    delta = x[4] - math.atan2(d[1], d[0])
    vs = x[3] * math.sin(delta)
    J = np.zeros((1, 7))
    J[0, 0], J[0, 1] = vs * -d[1] / rho**2, vs * d[0] / rho**2
    J[0, 3], J[0, 4] = math.cos(delta), -vs
    return J


def radar_ego_jacobian(J: np.ndarray, ext: RadarExtrinsic, det: RadarDetection, ego: EgoState) -> np.ndarray:
    """(1, 4) analytic Jacobian of the range-rate residual (compensated rate - radar_h7) w.r.t. the ego's
    (x, y, psi, r). `J` is `radar_jacobian7` at the sensor's world position. Position and heading move that
    position (x_s = ego_xy + R(psi) e); the yaw rate enters the compensation through the lever arm."""
    c, s = math.cos(ego.psi), math.sin(ego.psi)
    dsw_dpsi = np.array([-s * ext.x - c * ext.y, c * ext.x - s * ext.y])
    a = ext.yaw + det.azimuth
    return np.array(
        [[J[0, 0], J[0, 1], float(J[0, :2] @ dsw_dpsi), -ext.y * math.cos(a) + ext.x * math.sin(a)]]
    )
