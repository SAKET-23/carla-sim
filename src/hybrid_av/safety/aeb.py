"""Brake-only AEB (control-3 4.3): pure function over path objects, three input adapters. Never steers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hybrid_av.planning.route import Route
from hybrid_av.types import EgoState, ObjectState
from hybrid_av.vehicle.actuation import LongitudinalMap, brake_for

G = 9.81
EGO_FRONT_M = (
    1.7  # CG to front bumper (VehicleParams.a + 0.5); shortcut: default ego box, upgrade for other vehicles
)
_LM = LongitudinalMap()  # default plant map: brake 1 = 5 m/s²


def full_brake_decel(lm: LongitudinalMap) -> float:
    """Decel beyond coasting at brake = 1 (the most the vehicle can deliver through the map)."""
    return float(lm.brake_decels[-1]) if lm.brake_levels else 1.0 / lm.brake_gain


def aeb_decel(mu_hat: float, cfg: AebConfig, lm: LongitudinalMap = _LM) -> float:
    """Braking the AEB commands and plans with: min(a_max, 0.95 mu g, full brake of the map)."""
    return min(cfg.a_max, cfg.brake_factor * mu_hat * G, full_brake_decel(lm))


@dataclass(frozen=True, slots=True)
class PathObject:
    range_m: float  # ahead of the front bumper to the object's nearest point
    lateral_m: float  # left of the straight-ahead line, to the object centre
    half_width_m: float
    closing_speed: float  # m/s, positive when closing
    source: str  # "gt" | "radar" | "costmap"


@dataclass(frozen=True, slots=True)
class AebState:
    engaged: bool = False
    streak: int = 0
    clear_s: float = 0.0


@dataclass
class AebConfig:
    t_aeb: float = 0.8
    a_thr_factor: float = 0.65
    d0: float = 1.0
    sweep_margin: float = 0.3
    persist_ticks: int = 2
    brake_factor: float = 0.95
    a_max: float = 9.0  # cap, replaced by the calibrated map until B4 measures full-brake decel
    release_speed: float = 0.3
    release_clear_s: float = 0.5
    dt: float = 0.05
    arc_rad: float = 0.5  # heading change over which the steering arc is trusted (inf: to the quarter circle)


def _in_path(o: PathObject, delta: float, wheelbase: float, width: float, cfg: AebConfig) -> bool:
    off = 0.0  # lateral offset of the steering arc at the object's range (left positive)
    if abs(delta) >= 0.01:
        R = wheelbase / math.tan(delta)
        x = min(max(o.range_m, 0.0), abs(R) * math.sin(min(cfg.arc_rad, math.pi / 2)))
        off = math.copysign(abs(R) - math.sqrt(R * R - x * x), R)
    return abs(o.lateral_m - off) - o.half_width_m < width / 2 + cfg.sweep_margin


def aeb(
    objects: Sequence[PathObject],
    v: float,
    mu_hat: float,
    state: AebState,
    cfg: AebConfig,
    delta: float = 0.0,
    wheelbase: float = 2.8,
    width: float = 1.9,
    lm: LongitudinalMap = _LM,
) -> tuple[bool, float, AebState]:
    """(engaged, brake in [0, 1], next state). Brake only: steering and throttle are the caller's to leave alone."""
    a_dec = aeb_decel(mu_hat, cfg, lm)
    a_thr = cfg.a_thr_factor / cfg.brake_factor * a_dec  # 0.65 mu g where grip limits, less if the brakes do
    hit = [
        o
        for o in objects
        if o.closing_speed > 0 and o.range_m >= 0 and _in_path(o, delta, wheelbase, width, cfg)
    ]
    trig = any(
        o.range_m / o.closing_speed < cfg.t_aeb
        or o.closing_speed**2 / (2 * max(o.range_m - cfg.d0, 0.1)) > a_thr
        for o in hit
    )
    if state.engaged:
        clear = 0.0 if hit else state.clear_s + cfg.dt
        # a threat in the path holds the brake down to standstill (no 1-on/2-off chatter at creep speed)
        if (v < cfg.release_speed and not hit) or clear >= cfg.release_clear_s - 1e-9:
            return False, 0.0, AebState()
        nxt = AebState(True, 0, clear)
    else:
        streak = state.streak + 1 if trig else 0
        nxt = AebState(streak >= cfg.persist_ticks, streak, 0.0)
        if not nxt.engaged:
            return False, 0.0, nxt
    return True, brake_for(lm, a_dec), nxt


def objects_from_ground_truth(ego: EgoState, objs: Sequence[ObjectState], cfg: AebConfig) -> list[PathObject]:
    c, s = math.cos(ego.psi), math.sin(ego.psi)
    out = []
    for o in objs:
        dx, dy = o.x - ego.x, o.y - ego.y
        f, lat = c * dx + s * dy, -s * dx + c * dy
        yaw = o.yaw - ego.psi
        ext_f = abs(math.cos(yaw)) * o.length / 2 + abs(math.sin(yaw)) * o.width / 2
        ext_l = abs(math.sin(yaw)) * o.length / 2 + abs(math.cos(yaw)) * o.width / 2
        if f + ext_f < EGO_FRONT_M:
            continue  # beside or behind the bumper
        vf = c * o.vx + s * o.vy
        out.append(PathObject(max(f - ext_f - EGO_FRONT_M, 0.0), lat, ext_l, ego.vx - vf, "gt"))
    return out


def _at(route: Route, s: float) -> np.ndarray:
    q = route.sample(np.array([s]))
    return np.array([q["x"][0], q["y"][0]])


def objects_from_route(
    ego: EgoState,
    objs: Sequence[ObjectState],
    route: Route,
    ego_s: float | None = None,
    horizon_m: float = 80.0,
) -> list[PathObject]:
    """Path = the route centreline held at the ego's own lateral offset, so there is no arc limit to tune: range is
    the arc length along the route, lateral the offset from the path. Call `aeb` with delta = 0. `ego_s` (the stack's
    route s) picks the right pass of a route that revisits a point; objects are projected near it, nearest foot wins.
    shortcut: the path is the route, not the planned trajectory; a plan that leaves the route by more than the swept
    width is not followed, upgrade to the plan's samples when AEB runs behind the frenet planner."""
    pe = route.project(ego.x, ego.y, ego_s)
    out = []
    for o in objs:
        if ego_s is None:
            p = route.project(o.x, o.y)
        else:
            cand = [route.project(o.x, o.y, ego_s + h) for h in (0.0, 30.0, 60.0)]
            p = min(cand, key=lambda c: math.hypot(*(np.array([o.x, o.y]) - _at(route, c.s))))
        foot = math.hypot(*(np.array([o.x, o.y]) - _at(route, p.s)))
        if not -5.0 < p.s - pe.s < horizon_m or foot > abs(p.lateral) + 0.5:
            continue  # off the window, or past an end of the route (the foot is clamped there)
        yaw = o.yaw - p.heading
        ext_f = abs(math.cos(yaw)) * o.length / 2 + abs(math.sin(yaw)) * o.width / 2
        ext_l = abs(math.sin(yaw)) * o.length / 2 + abs(math.cos(yaw)) * o.width / 2
        if p.s - pe.s + ext_f < EGO_FRONT_M:
            continue  # beside or behind the bumper
        vf = math.cos(p.heading) * o.vx + math.sin(p.heading) * o.vy
        out.append(
            PathObject(
                max(p.s - pe.s - ext_f - EGO_FRONT_M, 0.0), p.lateral - pe.lateral, ext_l, ego.vx - vf, "gt"
            )
        )
    return out


def objects_from_radar(
    detections: Sequence[tuple[float, float, float]],
    cfg: AebConfig,
    gap_m: float = 2.0,
    lat_gap_m: float = 1.5,
) -> list[PathObject]:
    """`detections` = (depth m, azimuth rad, closing speed m/s along the line of sight), sensor at the bumper.
    Greedy clustering by range and lateral gaps; one object per cluster (nearest range, lateral extent)."""
    pts = sorted((d * math.cos(a), d * math.sin(a), vel) for d, a, vel in detections)
    clusters: list[list[tuple[float, float, float]]] = []
    for p in pts:
        for cl in clusters:
            if p[0] - cl[-1][0] < gap_m and min(abs(p[1] - q[1]) for q in cl) < lat_gap_m:
                cl.append(p)
                break
        else:
            clusters.append([p])
    return [
        PathObject(
            cl[0][0],
            (max(q[1] for q in cl) + min(q[1] for q in cl)) / 2,
            (max(q[1] for q in cl) - min(q[1] for q in cl)) / 2,
            float(np.median([q[2] for q in cl])),
            "radar",
        )
        for cl in clusters
    ]


def objects_from_costmap(
    cells_xy: np.ndarray, v: float, cfg: AebConfig, cell_m: float = 0.2
) -> list[PathObject]:
    """`cells_xy` (n, 2): occupied cell centres (ahead, left) of the bumper. Static cells: closing speed = ego speed.
    The nearest cell per `cell_m` lateral column; `aeb` itself keeps only those in the swept path."""
    best: dict[int, tuple[float, float]] = {}
    for x, y in np.asarray(cells_xy, float).reshape(-1, 2):
        k = round(y / cell_m)
        if x >= 0 and (k not in best or x < best[k][0]):
            best[k] = (x, y)
    return [
        PathObject(x - cell_m / 2 if x > cell_m / 2 else 0.0, y, cell_m / 2, v, "costmap")
        for x, y in best.values()
    ]
