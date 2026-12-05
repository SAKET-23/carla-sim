"""Synthetic targets with closed-form ground truth and noisy LiDAR-box and radar observations."""

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hybrid_av.geometry import rotate, world_to_base
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.tracking.radar import RadarExtrinsic, sensor_velocity_base
from hybrid_av.types import EgoState, ObjectClass, ObjectState

FRONT = RadarExtrinsic("front", 2.4, 0.0, 0.7, 0.0)
_HALF_FOV = math.radians(15)
EGO_SPEED = 15.0


@dataclass(frozen=True, slots=True)
class SyntheticScenario:
    t: np.ndarray  # (T,) scan times
    gt: list[tuple[ObjectState, ...]]  # per scan, true states incl. yaw_rate and ax, ay
    boxes: list[tuple[Box3D, ...]]  # noisy LiDAR boxes in base_link, with dropout and clutter
    radar: list[tuple[RadarDetection, ...]]
    ego: list[EgoState]


def yaw_rate_bias(seed: int, sigma: float = 0.005) -> float:
    """Seeded constant yaw-rate bias, rad/s (a gyro offset: the heading error grows linearly)."""
    return float(np.random.default_rng(seed).normal(scale=sigma))


def biased_pose(e: EgoState, bias: float) -> EgoState:
    """The pose the tracker sees: heading integrated from a gyro with a constant `bias`; position is exact."""
    return dataclasses.replace(e, psi=e.psi + bias * e.t, r=e.r + bias)


def _stb(t: np.ndarray, x0: float) -> list[tuple]:
    """(x, y, yaw, v, yaw_rate, a) at times t: 4 s straight, 4 s turn at 0.3 rad/s, 4 s braking at 3 m/s^2."""
    v0, w = 15.0, 0.3
    out = []
    x1 = x0 + v0 * 4
    x2 = x1 + v0 * math.sin(w * 4) / w
    y2 = v0 * (1 - math.cos(w * 4)) / w
    for s in t:
        if s < 4:
            out.append((x0 + v0 * s, 0.0, 0.0, v0, 0.0, 0.0))
        elif s < 8:
            p = w * (s - 4)
            out.append((x1 + v0 * math.sin(p) / w, v0 * (1 - math.cos(p)) / w, p, v0, w, 0.0))
        else:
            u, psi = s - 8, w * 4
            d = v0 * u - 1.5 * u * u
            out.append((x2 + d * math.cos(psi), y2 + d * math.sin(psi), psi, v0 - 3 * u, 0.0, -3.0))
    return out


def _state(i, x, y, yaw, v, w, a, cls=ObjectClass.CAR) -> ObjectState:
    c, s = math.cos(yaw), math.sin(yaw)
    return ObjectState(i, cls, x, y, 0.8, yaw, 4.5, 1.8, 1.6, v * c, v * s, a * c, a * s, None, w)


def _radar(o: ObjectState, ego: EgoState, rng, sigma_rr: float):
    p = world_to_base(np.array([o.x, o.y]), ego)
    d = p - np.array([FRONT.x, FRONT.y])
    az = math.atan2(d[1], d[0]) - FRONT.yaw
    if abs(az) > _HALF_FOV or d[0] <= 0:
        return None
    depth = float(np.hypot(*d))
    v_obj = rotate(np.array([o.vx, o.vy]), -ego.psi)
    rel = float((v_obj - sensor_velocity_base(FRONT, ego)) @ (d / depth)) + rng.normal(scale=sigma_rr)
    return RadarDetection(depth, az, 0.0, rel, "front")


def make_scenario(
    kind: Literal["straight_turn_brake", "crossing", "occlusion", "clutter"],
    seed: int,
    dt: float = 0.05,
    sigma_pos: float = 0.3,
    sigma_radar_rr: float = 0.25,
    dropout: float = 0.0,
    clutter_rate: float = 0.0,
) -> SyntheticScenario:
    rng = np.random.default_rng(seed)
    T = 12.0 if kind == "straight_turn_brake" else 10.0
    t = np.arange(0.0, T, dt)
    ego = [EgoState(s, EGO_SPEED * s, 0.0, 0.0, EGO_SPEED, 0.0, 0.0) for s in t]
    if kind == "straight_turn_brake":
        tracks = [[_state(0, *k) for k in _stb(t, 25.0)]]
    elif kind == "crossing":  # two constant-velocity targets crossing paths ahead of the ego
        tracks = [
            [_state(0, 40 + 15 * s, -8 + 2 * s, math.atan2(2, 15), math.hypot(15, 2), 0.0, 0.0) for s in t],
            [_state(1, 40 + 15 * s, 8 - 2 * s, math.atan2(-2, 15), math.hypot(15, 2), 0.0, 0.0) for s in t],
        ]
    else:  # occlusion, clutter: one lead car at constant speed
        tracks = [[_state(0, 30 + 15 * s, 1.0, 0.0, 15.0, 0.0, 0.0) for s in t]]
    gap = range(round(2.0 / dt), round(2.0 / dt) + round(1.0 / dt)) if kind == "occlusion" else ()
    gt, boxes, radar = [], [], []
    for i, e in enumerate(ego):
        objs = tuple(tr[i] for tr in tracks)
        bs, rs = [], []
        for o in objs:
            if i in gap or rng.random() < dropout:
                continue
            p = world_to_base(np.array([o.x, o.y]), e) + rng.normal(scale=sigma_pos, size=2)
            bs.append(Box3D(p[0], p[1], o.z, o.length, o.width, o.height, o.yaw - e.psi, o.cls, 1.0))
        for _ in range(rng.poisson(clutter_rate)):
            p = rng.uniform([-30, -20], [60, 20])
            bs.append(
                Box3D(p[0], p[1], 0.8, 4.5, 1.8, 1.6, rng.uniform(-math.pi, math.pi), ObjectClass.CAR, 0.5)
            )
        for o in objs:
            r = _radar(o, e, rng, sigma_radar_rr)
            if r is not None:
                rs.append(r)
        gt.append(objs)
        boxes.append(tuple(bs))
        radar.append(tuple(rs))
    return SyntheticScenario(t, gt, boxes, radar, ego)
