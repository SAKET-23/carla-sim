"""Cartesian <-> Frenet conversion (Werling 2010) about a `Route`, and the quintic/quartic polynomials (planning-3 task 1).

d is left positive; ``s_dot, s_ddot`` are time derivatives of arc length, ``d_dot, d_ddot`` of the lateral offset.
Heading is the route heading plus atan2(d_dot, s_dot (1 - kr d)): finite at any speed (the route heading at a standstill).
The inverse builds velocity and acceleration in the route frame, so it never divides by s_dot (the low-speed mode).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybrid_av.geometry import wrap_angle
from hybrid_av.planning.route import Route

_V_HEADING = (
    0.5  # m/s: below this the velocity direction is blended out of the heading (atan2 of ~0 / ~0 is noise)
)
_H = 1.0  # m, step of the central difference for the route curvature derivative


@dataclass(frozen=True, slots=True)
class FrenetState:
    s: float
    s_dot: float
    s_ddot: float
    d: float
    d_dot: float
    d_ddot: float


def _ref(route: Route, s: float) -> tuple[float, float, float, float, float]:
    lo, hi = max(s - _H, 0.0), min(s + _H, route.length)  # one-sided (span H) at the route ends
    # shortcut: psi and d_dot match the 0.5 m polyline only to within kappa*ds/2; switch to a spline reference if A6/A8 need tighter.
    r = route.sample(np.array([lo, s, hi]))
    return r["x"][1], r["y"][1], r["psi"][1], r["kappa"][1], (r["kappa"][2] - r["kappa"][0]) / (hi - lo)


def _one_minus_kd(kr: float, d: float) -> float:
    if 1.0 - kr * d <= 1e-6:
        raise ValueError(f"d={d:.2f} m is at or past the centre of curvature (1/kappa = {1 / kr:.2f} m)")
    return 1.0 - kr * d


def cartesian_to_frenet(
    route: Route,
    x: float,
    y: float,
    psi: float,
    v: float,
    a: float,
    kappa: float,
    s_hint: float | None = None,
) -> FrenetState:
    """Frenet state of a vehicle at (x, y) heading psi, speed v, tangential acceleration a, path curvature kappa."""
    s = route.project(x, y, s_hint).s
    for _ in range(8):  # foot point of the normal field used by frenet_to_cartesian (not of the polyline)
        rx, ry, th, kr, _ = _ref(route, s)
        step = ((x - rx) * np.cos(th) + (y - ry) * np.sin(th)) / max(
            1.0 - kr * ((y - ry) * np.cos(th) - (x - rx) * np.sin(th)), 0.1
        )
        s = float(np.clip(s + step, 0.0, route.length))
        if abs(step) < 1e-10:
            break
    rx, ry, th, kr, dkr = _ref(route, s)
    d = (y - ry) * np.cos(th) - (x - rx) * np.sin(th)
    q = _one_minus_kd(kr, d)
    dth = wrap_angle(psi - th)
    cos, tan = np.cos(dth), np.tan(dth)
    dp = q * tan  # d' = dd/ds
    s_dot = v * cos / q
    A = kappa * q / cos - kr
    B = dkr * d + kr * dp
    ddp = -B * tan + q / cos**2 * A
    s_ddot = (a * cos - s_dot**2 * (dp * A - B)) / q
    return FrenetState(
        float(s),
        float(s_dot),
        float(s_ddot),
        float(d),
        float(v * np.sin(dth)),
        float(ddp * s_dot**2 + dp * s_ddot),
    )


def frenet_to_cartesian(route: Route, st: FrenetState) -> tuple[float, float, float, float, float, float]:
    """(x, y, psi, v, kappa, a) of a Frenet state."""
    rx, ry, th, kr, dkr = _ref(route, st.s)
    q = _one_minus_kd(kr, st.d)
    vt, vn = st.s_dot * q, st.d_dot  # velocity in the route frame (tangent, normal)
    at = st.s_ddot * q - st.s_dot * (dkr * st.s_dot * st.d + 2 * kr * st.d_dot)  # acceleration, same frame
    an = st.d_ddot + kr * st.s_dot * vt
    v = float(np.hypot(vt, vn))
    # no division by s_dot, so the standstill and low-speed cases are exact; kappa is undefined at v = 0
    a, kappa = ((vt * at + vn * an) / v, (vt * an - vn * at) / v**3) if v > 1e-6 else (at, kr)
    return (
        float(rx - st.d * np.sin(th)),
        float(ry + st.d * np.cos(th)),
        float(th + np.arctan2(vn, vt)),
        v,
        float(kappa),
        float(a),
    )


def quintic(x0, v0, a0, x1, v1, a1, T) -> np.ndarray:
    """Coefficients c0..c5 (ascending powers of t) of the quintic with the given states at t=0 and t=T."""
    M = np.array([[T**3, T**4, T**5], [3 * T**2, 4 * T**3, 5 * T**4], [6 * T, 12 * T**2, 20 * T**3]])
    rhs = [x1 - (x0 + v0 * T + a0 * T**2 / 2), v1 - (v0 + a0 * T), a1 - a0]
    return np.array([x0, v0, a0 / 2, *np.linalg.solve(M, rhs)])


def quartic(x0, v0, a0, v1, a1, T) -> np.ndarray:
    """Coefficients c0..c4 of the quartic with x, v, a at t=0 and v, a (free end position) at t=T."""
    M = np.array([[3 * T**2, 4 * T**3], [6 * T, 12 * T**2]])
    return np.array([x0, v0, a0 / 2, *np.linalg.solve(M, [v1 - (v0 + a0 * T), a1 - a0])])


def frenet_to_cartesian_arrays(route: Route, s, s_dot, s_ddot, d, d_dot, d_ddot) -> dict[str, np.ndarray]:
    """`frenet_to_cartesian` on arrays of one shape (the lattice hot path).

    Returns x, y, psi, v, kappa, a, lat_acc; every entry is NaN where ``1 - kr d <= 0`` (the scalar version raises).
    """
    s, s_dot, s_ddot, d, d_dot, d_ddot = np.broadcast_arrays(
        *(np.asarray(v, np.float64) for v in (s, s_dot, s_ddot, d, d_dot, d_ddot))
    )
    lo, hi = np.maximum(s - _H, 0.0), np.minimum(s + _H, route.length)
    r = route.sample(np.concatenate([lo.ravel(), s.ravel(), hi.ravel()]))
    n = s.size
    rx, ry, th, kr = (r[k][n : 2 * n].reshape(s.shape) for k in ("x", "y", "psi", "kappa"))
    dkr = ((r["kappa"][2 * n :] - r["kappa"][:n]) / (hi.ravel() - lo.ravel())).reshape(s.shape)
    q = 1.0 - kr * d
    bad = q <= 1e-6
    q = np.where(bad, 1.0, q)
    vt, vn = s_dot * q, d_dot
    at = s_ddot * q - s_dot * (dkr * s_dot * d + 2 * kr * d_dot)
    an = d_ddot + kr * s_dot * vt
    v = np.hypot(vt, vn)
    moving = v > 1e-6
    vs = np.where(moving, v, 1.0)
    a = np.where(moving, (vt * at + vn * an) / vs, at)
    lat = np.where(moving, (vt * an - vn * at) / vs, 0.0)
    kappa = np.where(moving, lat / vs**2, kr)
    out = {
        "x": rx - d * np.sin(th),
        "y": ry + d * np.cos(th),
        "psi": th
        + np.arctan2(vn, vt) * np.clip(v / _V_HEADING, 0.0, 1.0),  # route heading at a crawl, not noise
        "v": v,
        "kappa": kappa,
        "a": a,
        "lat_acc": lat,
    }
    return {k: np.where(bad, np.nan, val) for k, val in out.items()}
