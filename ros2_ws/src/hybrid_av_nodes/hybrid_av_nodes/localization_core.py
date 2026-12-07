"""Aligns KISS-ICP odometry to the map once at start. Pure core: no rclpy.

The map -> odom alignment is fixed from the ground-truth pose at the first odom stamp and never updated (initialisation only: after
that the output is odometry, so ATE excludes nothing). Later ground-truth poses feed the divergence monitor, which
raises `localization_failed` but never changes the output (01-theory/localization.md section 3).
"""

import math
from collections import deque

from hybrid_av.types import EgoState


class LocalizationCore:
    def __init__(self, divergence_m: float = 2.0) -> None:
        self.divergence_m = divergence_m
        self.localization_failed = False
        self._gt: EgoState | None = None  # latest ground truth
        self._hist: deque[tuple[float, EgoState]] = deque(
            maxlen=200
        )  # recent (t, GT), same sim clock as odom
        self._align: tuple[float, float, float] | None = None  # map -> odom (x, y, yaw)
        self._pending: tuple[float, float, float, float] | None = (
            None  # first odom (t, x, y, yaw) awaiting its GT
        )
        self._vx = self._vy = self._r = 0.0

    def on_ground_truth(self, t: float, ego: EgoState) -> None:
        self._gt = ego
        self._hist.append((t, ego))

    def on_wheel(self, t: float, vx: float, vy: float) -> None:
        self._vx, self._vy = vx, vy

    def on_imu(self, t: float, gz: float) -> None:
        self._r = gz

    def map_to_odom(self) -> tuple[float, float, float]:
        return self._align if self._align is not None else (0.0, 0.0, 0.0)

    def _gt_at(self, t: float) -> EgoState:
        # Interpolated GT at t; only called for t within the buffered range, or before its oldest sample (nearest).
        h = self._hist
        if t <= h[0][0]:
            return h[0][1]
        for (t0, a), (t1, b) in zip(h, list(h)[1:]):
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                dpsi = math.atan2(math.sin(b.psi - a.psi), math.cos(b.psi - a.psi))
                return EgoState(t=t, x=a.x + f * (b.x - a.x), y=a.y + f * (b.y - a.y), psi=a.psi + f * dpsi,
                                vx=a.vx, vy=a.vy, r=a.r)  # fmt: skip
        return h[-1][1]

    def on_odom(self, t: float, x: float, y: float, yaw: float) -> EgoState | None:
        if self._align is None:
            if self._pending is None:
                self._pending = (t, x, y, yaw)
            pt, px, py, pyaw = self._pending
            if not self._hist or self._hist[-1][0] < pt:
                return None  # wait for GT at or after the first odom stamp (receive order is not stamp order)
            g = self._gt_at(pt)
            dyaw = math.atan2(math.sin(g.psi - pyaw), math.cos(g.psi - pyaw))
            c, s = math.cos(dyaw), math.sin(dyaw)
            self._align = (g.x - (c * px - s * py), g.y - (s * px + c * py), dyaw)
        ax, ay, ayaw = self._align
        c, s = math.cos(ayaw), math.sin(ayaw)
        ego = EgoState(t=t, x=ax + c * x - s * y, y=ay + s * x + c * y, psi=yaw + ayaw,
                       vx=self._vx, vy=self._vy, r=self._r)  # fmt: skip
        if self._gt is not None and math.hypot(ego.x - self._gt.x, ego.y - self._gt.y) > self.divergence_m:
            self.localization_failed = True
        return ego
