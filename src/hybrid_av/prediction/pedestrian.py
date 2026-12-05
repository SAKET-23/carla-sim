"""Pedestrian hypotheses: continue, stop, cross (topics/prediction.md 4.4)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hybrid_av.types import Hypothesis, TrackDetail


@dataclass(frozen=True, slots=True)
class RoadEdge:
    """distance(x, y): m to the drivable area; normal(x, y): unit vector from the point towards it."""

    distance: Callable[[float, float], float]
    normal: Callable[[float, float], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class PedestrianConfig:
    r0: float = 0.3
    r_slope: float = 0.8
    r_cap: float = 2.5
    r_stop: float = 0.3
    cross_speed: float = 1.2  # PRD-05 grid
    edge_dist: float = 3.0
    slow_speed: float = 1.5  # plus the tracker's speed sigma
    decel: float = 0.2  # m/s^2 along the velocity counted as decelerating
    cross_angle: float = 1.5707963267948966  # PRD-05
    p_continue: float = 0.3529215104426031  # PRD-05 outcome frequencies
    p_stop: float = 0.35129333476440916
    p_cross: float = 0.29578515479298767


def predict_pedestrian(
    detail: TrackDetail, road: RoadEdge | None, cfg: PedestrianConfig, steps: int = 30, dt: float = 0.1
) -> tuple[Hypothesis, ...]:
    o = detail.obj
    speed = float(np.hypot(o.vx, o.vy))
    psi = float(np.arctan2(o.vy, o.vx)) if speed > 0.1 else o.yaw
    t = np.arange(steps + 1) * dt
    grow = np.minimum(cfg.r_cap, cfg.r0 + cfg.r_slope * t)

    def hyp(p, vx, vy, h_psi, radius):
        return Hypothesis(p, o.x + vx * t, o.y + vy * t, np.full(steps + 1, h_psi), radius)

    stop_r = np.full(steps + 1, cfg.r_stop)
    spec = [("continue", cfg.p_continue, hyp(0, o.vx, o.vy, psi, grow))]
    if road is None:
        spec.append(("stop", cfg.p_stop, hyp(0, 0.0, 0.0, psi, stop_r)))
    else:
        d = road.distance(o.x, o.y)
        near = d <= cfg.edge_dist
        slow = speed < cfg.slow_speed + float(
            np.sqrt(max(detail.P[3, 3], 0.0))
        )  # within the tracker's speed noise
        decelerating = speed > 0.1 and (o.ax * o.vx + o.ay * o.vy) / speed < -cfg.decel
        if near and (slow or decelerating):
            spec.append(("stop", cfg.p_stop, hyp(0, 0.0, 0.0, psi, stop_r)))
        if near:
            nx, ny = road.normal(o.x, o.y)
            aligned = speed > 0.1 and (o.vx * nx + o.vy * ny) / speed >= np.cos(cfg.cross_angle)
            if aligned or slow:
                spec.append(
                    (
                        "cross",
                        cfg.p_cross,
                        hyp(0, cfg.cross_speed * nx, cfg.cross_speed * ny, np.arctan2(ny, nx), grow),
                    )
                )
    total = sum(p for _, p, _ in spec)
    return tuple(Hypothesis(p / total, h.x, h.y, h.psi, h.radius) for _, p, h in spec)
