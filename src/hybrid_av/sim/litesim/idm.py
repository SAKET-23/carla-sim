"""Intelligent Driver Model car following (defaults are chosen parameters, not literature claims)."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IdmParams:
    v0: float = 13.9
    T: float = 1.5
    a: float = 1.0
    b: float = 2.0
    s_min: float = 2.0
    delta: float = 4.0
    a_floor: float = -9.0


def idm_accel(v: float, v_lead: float | None, gap: float | None, p: IdmParams) -> float:
    """Acceleration; `gap` is the bumper gap in m, None means free road."""
    free = 1.0 - (v / p.v0) ** p.delta
    if gap is None:
        return p.a * free
    if gap <= 0.0:
        return p.a_floor
    dv = 0.0 if v_lead is None else v - v_lead
    s_star = p.s_min + v * p.T + v * dv / (2.0 * math.sqrt(p.a * p.b))
    return max(p.a * (free - (s_star / gap) ** 2), p.a_floor)


def idm_step(
    s: float, v: float, gap: float | None, v_lead: float | None, dt: float, p: IdmParams
) -> tuple[float, float]:
    """Semi-implicit Euler: v first (clipped at 0), then s with the new v."""
    v = max(v + idm_accel(v, v_lead, gap, p) * dt, 0.0)
    return s + v * dt, v
