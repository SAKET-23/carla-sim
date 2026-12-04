"""Surrogate safety measures from an all-actor trace (report-only; the pass rules live in the scenarios)."""

import re

import numpy as np


def _ids(trace: dict) -> list[int]:
    return sorted(int(m.group(1)) for k in trace if (m := re.fullmatch(r"act(\d+)_x", k)))


def _ego_vel(trace: dict) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(trace["psi"]), np.sin(trace["psi"])
    return trace["vx"] * c - trace["vy"] * s, trace["vx"] * s + trace["vy"] * c


def min_ttc(trace: dict) -> float:
    """Smallest centre distance / closing speed over every actor and tick (inf if never closing)."""
    evx, evy = _ego_vel(trace)
    best = np.inf
    for i in _ids(trace):
        rx, ry = trace[f"act{i}_x"] - trace["x"], trace[f"act{i}_y"] - trace["y"]
        d = np.hypot(rx, ry)
        closing = -(rx * (trace[f"act{i}_vx"] - evx) + ry * (trace[f"act{i}_vy"] - evy)) / np.maximum(d, 1e-9)
        with np.errstate(invalid="ignore"):
            ok = closing > 1e-9
        if ok.any():
            best = min(best, float(np.min(d[ok] / closing[ok])))
    return best


def pet(trace: dict, conflict: tuple[float, float]) -> float:
    """Post-encroachment time: |t_ego - t_actor| of closest approach to the conflict point (min over actors)."""
    cx, cy = conflict
    t_ego = trace["t"][np.argmin(np.hypot(trace["x"] - cx, trace["y"] - cy))]
    best = np.inf
    for i in _ids(trace):
        d = np.hypot(trace[f"act{i}_x"] - cx, trace[f"act{i}_y"] - cy)
        if not np.isnan(d).all():
            best = min(best, abs(float(t_ego - trace["t"][np.nanargmin(d)])))
    return best


def rss_longitudinal(v_r: float, v_f: float, gap: float, params: dict) -> float:
    """RSS longitudinal safety margin `gap - d_min` (m); negative means the RSS distance is violated."""
    rho, a, b_min, b_max = params["rho"], params["a_max_accel"], params["b_min"], params["b_max"]
    d_min = v_r * rho + 0.5 * a * rho**2 + (v_r + rho * a) ** 2 / (2 * b_min) - v_f**2 / (2 * b_max)
    return gap - max(d_min, 0.0)
