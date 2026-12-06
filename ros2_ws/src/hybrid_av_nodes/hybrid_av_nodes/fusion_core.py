"""FusionCore: thin pure wrapper over FusionGraph (no rclpy). Planar inputs, dead-reckoned between keys."""

from __future__ import annotations

import math

import numpy as np

from hybrid_av.localization.graph import FusionGraph, GraphConfig
from hybrid_av.types import EgoState

_PROP_SIGMA_V = 0.2  # m/s of position sigma growth per second while no odometry key arrives


def _se2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], float)


class FusionCore:
    def __init__(
        self, cfg: GraphConfig | None = None, lag_s: float = 5.0, graph=None, gnss_origin=None
    ) -> None:
        self.graph = graph or FusionGraph(
            cfg or GraphConfig(imu_accel_sigma=0.01, imu_gyro_sigma=0.0005, imu_bias_walk=1e-5), lag_s
        )
        self.gnss_origin = gnss_origin  # (lat, lon, alt) of the map origin; None: GNSS is not used
        self._prev: np.ndarray | None = None
        self._sigma = float("inf")

    def on_odom(self, t: float, x: float, y: float, yaw: float) -> None:
        T = _se2(x, y, yaw)  # shortcut: the first pose is the initial map pose, so map == KISS odom frame
        self.graph.add_odometry(t, T if self._prev is None else np.linalg.inv(self._prev) @ T)
        self._prev = T

    def on_imu(self, t: float, accel, gyro) -> None:
        self.graph.add_imu(t, np.asarray(accel, float), np.asarray(gyro, float))

    def on_wheel(self, t: float, vx: float, wz: float = 0.0) -> None:  # wz ignored on purpose (CF-8)
        if self._prev is not None:
            self.graph.add_wheel(t, vx)

    def on_gnss(self, t: float, lat: float, lon: float, alt: float) -> None:
        if self._prev is not None and self.gnss_origin is not None:
            from hybrid_av.localization.graph import gnss_to_map

            self.graph.add_gnss(t, gnss_to_map(lat, lon, alt, self.gnss_origin))

    def ego_state(self, t: float) -> tuple[EgoState, np.ndarray]:
        """Latest key propagated to `t` at its own velocity; covariance grows with the gap."""
        e, P = self.graph.estimate(t)
        dt = max(t - e.t, 0.0)
        c, s = math.cos(e.psi), math.sin(e.psi)
        e = EgoState(
            t=e.t + dt, x=e.x + (c * e.vx - s * e.vy) * dt, y=e.y + (s * e.vx + c * e.vy) * dt,
            psi=e.psi + e.r * dt, vx=e.vx, vy=e.vy, r=e.r, ax=e.ax,
        )  # fmt: skip
        P = P.copy()
        P[:2, :2] += (_PROP_SIGMA_V * dt) ** 2 * np.eye(2)
        self._sigma = float(math.sqrt(np.linalg.eigvalsh(P[:2, :2])[-1]))
        return e, P

    def loc_sigma(self) -> float:
        return self._sigma
