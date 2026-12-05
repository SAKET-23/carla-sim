"""Synthetic cut-in cases: a car in the adjacent lane drifts across the marking into the ego lane."""

from dataclasses import dataclass

import numpy as np

from hybrid_av.types import ObjectClass, ObjectState

HALF_LANE = 1.75  # ego lane centre line (y = 0) to the marking


@dataclass(frozen=True, slots=True)
class CutInCase:
    track: tuple[ObjectState, ...]  # truth per scan, world frame
    lane_polyline: np.ndarray  # (N, 2) ego lane centre line
    t_cross: float  # time the target centre crosses the marking, s
    label: int  # 1 = cut-in


def make_cutin(seed: int, dt: float = 0.1) -> CutInCase:
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.2, 1.2)  # lateral rate, m/s
    offset = rng.uniform(0.3, 1.5)  # centre-to-marking distance at t = 0, m
    v = rng.uniform(8.0, 20.0)  # longitudinal speed, m/s
    t_cross = offset / rate
    t = np.arange(0.0, t_cross + 3.0, dt)
    yaw = float(np.arctan2(-rate, v))
    track = tuple(
        ObjectState(
            0, ObjectClass.CAR, 20.0 + v * s, HALF_LANE + offset - rate * s, 0.8, yaw, 4.5, 1.8, 1.6, v, -rate
        )
        for s in t
    )
    xs = np.linspace(0.0, 20.0 + v * t[-1] + 20.0, 100)
    return CutInCase(track, np.stack([xs, np.zeros_like(xs)], axis=1), float(t_cross), 1)
