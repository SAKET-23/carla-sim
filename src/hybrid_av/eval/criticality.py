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


def min_time_headway(trace: dict, half_lane: float = 1.75, v_min: float = 1.0) -> float | None:
    """Smallest bumper gap / ego speed (s) to a vehicle ahead in the ego's own lane (inside half_lane of its heading
    line) while the ego moves faster than v_min; None if there never was one. Ground-truth actors, report-only."""
    length, _, off = trace["ego_box"]
    psi, moving = trace["psi"], trace["vx"] > v_min
    cx, cy = trace["x"] + off * np.cos(psi), trace["y"] + off * np.sin(psi)
    best = None
    for i in _ids(trace):
        dx, dy = trace[f"act{i}_x"] - cx, trace[f"act{i}_y"] - cy
        u, w = np.cos(psi) * dx + np.sin(psi) * dy, -np.sin(psi) * dx + np.cos(psi) * dy
        gap = u - (length + trace[f"act{i}_length"]) / 2
        with np.errstate(invalid="ignore"):
            ok = moving & (u > 0) & (np.abs(w) < half_lane)
        if ok.any():
            h = float(np.min(gap[ok] / trace["vx"][ok]))
            best = h if best is None else min(best, h)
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
    """Returns the margin gap - d_min in m (not d_min); negative means the RSS distance is violated."""
    rho, a, b_min, b_max = params["rho"], params["a_max_accel"], params["b_min"], params["b_max"]
    d_min = v_r * rho + 0.5 * a * rho**2 + (v_r + rho * a) ** 2 / (2 * b_min) - v_f**2 / (2 * b_max)
    return gap - max(d_min, 0.0)
