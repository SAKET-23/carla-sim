"""Fallback chain L0..L3 (control-3 4.1, 4.2): selector, pure pursuit, Stanley, speed PI, controlled stop."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import solve_continuous_are

from hybrid_av.mpc.controller import MPCResult
from hybrid_av.planning.route import Route
from hybrid_av.types import ActuatorCommand, Control, EgoState, LocalTrajectory
from hybrid_av.vehicle.actuation import LongitudinalMap, control_to_actuator
from hybrid_av.vehicle.params import VehicleParams

G = 9.81
DT = 0.05  # s, driving loop period (global constraint)
_DDELTA = 0.15  # rad per tick, steering slew of every non-primary level (= MPCConfig.ddelta_max)
_K_STANLEY, _K_SOFT = 1.0, 1.0  # Stanley gain and softening speed, m/s
_KP, _KI, _A_MAX, _I_MAX = 1.0, 0.3, 2.5, 5.0  # speed PI
_HOLD_A = 0.3  # m/s2, braking kept at standstill
_OK = ("solved", "solved_inaccurate", "hold")  # hold: the NMPC standstill hold is a healthy tick


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    d_hard_s: float = 0.040
    d_soft_s: float = 0.010
    fail_to_l2: int = 3
    misses_window: int = 10
    misses_to_l2: int = 3
    clean_to_l0: int = 5
    clean_after_miss: int = 20
    traj_stale_s: float = 0.5
    k_v: float = 0.4
    L0: float = 2.0
    L_min: float = 3.0
    L_max: float = 15.0
    a_stop_max: float = 4.0
    stop_mu_factor: float = 0.7
    mu_floor: float = 0.1
    jerk_max: float = 3.0
    l2: Literal["pure_pursuit", "stanley", "lqr"] = "lqr"  # F3-01: lower max cross-track
    l2_ff: bool = (
        True  # F3-01: curvature feedforward with the understeer gradient (not for lqr, which has its own)
    )
    l2_v_cap: float = 8.0  # m/s, L2 slows to this at l2_decel after the handover (degraded fallback)
    l2_decel: float = 2.0  # m/s2, comfort decel of that speed cap
    lqr_q: tuple[float, float, float, float] = (
        1.0,
        0.1,
        1.0,
        0.1,
    )  # error, rate, heading error, rate weights
    l2_ay_frac: float = (
        0.9  # L2 steering is limited so the steady-state ay stays below this fraction of mu_hat g
    )
    lqr_r: float = 10.0  # steering weight


@dataclass(frozen=True, slots=True)
class PiState:
    integ: float = 0.0


def a_stop(mu_hat: float, cfg: FallbackConfig) -> float:
    return min(cfg.a_stop_max, cfg.stop_mu_factor * max(mu_hat, cfg.mu_floor) * G)


def _pursuit(ego: EgoState, xs, ys, wheelbase: float, rear_offset: float, cfg: FallbackConfig) -> float:
    xr, yr = ego.x - rear_offset * np.cos(ego.psi), ego.y - rear_offset * np.sin(ego.psi)
    i = int(np.argmin(np.hypot(xs - xr, ys - yr)))
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs[i:]), np.diff(ys[i:])))])
    ld = float(np.clip(cfg.k_v * ego.vx + cfg.L0, cfg.L_min, cfg.L_max))
    # shortcut: past the end of the path the last point is the target, upgrade if a path shorter than L_d is used
    tx, ty = np.interp(ld, arc, xs[i:]), np.interp(ld, arc, ys[i:])
    alpha = np.arctan2(ty - yr, tx - xr) - ego.psi
    return float(np.arctan(2.0 * wheelbase * np.sin(alpha) / ld))


def pure_pursuit(ego, traj: LocalTrajectory, wheelbase: float, rear_offset: float, cfg) -> float:
    return _pursuit(ego, traj.x, traj.y, wheelbase, rear_offset, cfg)


def stanley(ego, traj: LocalTrajectory, wheelbase: float, cfg) -> float:
    """`wheelbase` is the CG-to-front-axle distance (callers pass VehicleParams.a): ego.x/y is the CG."""
    fx, fy = ego.x + wheelbase * np.cos(ego.psi), ego.y + wheelbase * np.sin(ego.psi)
    i = int(np.argmin(np.hypot(traj.x - fx, traj.y - fy)))
    j = min(i, len(traj.x) - 2)
    path_psi = np.arctan2(traj.y[j + 1] - traj.y[j], traj.x[j + 1] - traj.x[j])
    e = -np.sin(path_psi) * (fx - traj.x[i]) + np.cos(path_psi) * (fy - traj.y[i])  # left positive
    head = np.arctan2(np.sin(path_psi - ego.psi), np.cos(path_psi - ego.psi))
    return float(head + np.arctan2(-_K_STANLEY * e, ego.vx + _K_SOFT))


def lqr_gains(p: VehicleParams, cfg: FallbackConfig, v: float) -> np.ndarray:
    """K for u = -K [e, e', e_psi, e_psi'] on the dynamic bicycle error model (Rajamani 3.3), axle stiffnesses."""
    m, iz, a, b, cf, cr = p.m, p.Iz, p.a, p.b, p.Cf, p.Cr
    A = np.array([
        [0, 1, 0, 0],
        [0, -(cf + cr) / (m * v), (cf + cr) / m, (b * cr - a * cf) / (m * v)],
        [0, 0, 0, 1],
        [0, (b * cr - a * cf) / (iz * v), (a * cf - b * cr) / iz, -(a * a * cf + b * b * cr) / (iz * v)],
    ])  # fmt: skip
    B = np.array([[0.0], [cf / m], [0.0], [a * cf / iz]])
    S = solve_continuous_are(A, B, np.diag(cfg.lqr_q), np.array([[cfg.lqr_r]]))
    return (B.T @ S / cfg.lqr_r)[0]


def lqr(ego, traj: LocalTrajectory, p: VehicleParams, gains) -> float:
    """Path error at the CG, gain scheduled on speed, plus the steady-state feedforward for the curvature."""
    vg, kg = gains
    i = int(np.argmin(np.hypot(traj.x - ego.x, traj.y - ego.y)))
    j = min(i, len(traj.x) - 2)
    path_psi = np.arctan2(traj.y[j + 1] - traj.y[j], traj.x[j + 1] - traj.x[j])
    kappa, v = float(traj.kappa[i]), float(np.clip(ego.vx, vg[0], vg[-1]))
    e = -np.sin(path_psi) * (ego.x - traj.x[i]) + np.cos(path_psi) * (ego.y - traj.y[i])
    epsi = float(np.arctan2(np.sin(ego.psi - path_psi), np.cos(ego.psi - path_psi)))
    x = np.array([e, ego.vy + ego.vx * np.sin(epsi), epsi, ego.r - ego.vx * kappa])
    k = np.array([np.interp(v, vg, kg[:, c]) for c in range(4)])
    k_us = p.m / p.L * (p.b / p.Cf - p.a / p.Cr)
    epsi_ss = (
        -(p.b - p.a * p.m * v**2 / (p.Cr * p.L)) * kappa
    )  # CG heading minus path heading at steady state
    return float(-k @ x + (p.L + k_us * v**2) * kappa + k[2] * epsi_ss)


def speed_pi(state: PiState, ego, v_ref, a_ref, mu_hat, kappa, cfg) -> tuple[float, PiState]:
    if abs(kappa) > 1e-6:
        v_ref = min(v_ref, float(np.sqrt(0.7 * mu_hat * G / abs(kappa))))
    err = v_ref - ego.vx
    raw = _KP * err + _KI * state.integ + a_ref
    a = float(np.clip(raw, -a_stop(mu_hat, cfg), _A_MAX))
    integ = (
        state.integ if a != raw else float(np.clip(state.integ + err * DT, -_I_MAX, _I_MAX))
    )  # anti-windup
    return a, PiState(integ)


def _slew(target: float, last: float) -> float:
    return float(np.clip(target, last - _DDELTA, last + _DDELTA))


def controlled_stop(ego, route_or_none: Route | None, last_control: Control, mu_hat, cfg, params) -> Control:
    """L3: pure pursuit on the route centre line; L3b (no route): steering slewed to 0. Decel a_stop, jerk-limited."""
    if route_or_none is None:
        target = 0.0
    else:
        target = _pursuit(ego, route_or_none.x, route_or_none.y, params.L, params.b, cfg)
    delta = float(np.clip(_slew(target, last_control.delta), -params.max_steer, params.max_steer))
    lim = a_stop(mu_hat, cfg)
    ax = float(np.clip(-lim, last_control.ax - cfg.jerk_max * DT, last_control.ax + cfg.jerk_max * DT))
    # taper: |a| <= sqrt(2 (jerk_max/2) v) falls at jerk_max/2 as v -> 0 (half the budget absorbs the 0.2 s plant lag,
    # which otherwise leaves a_actual ~2 m/s2 at the stop and a 4 m/s3 spike); the floor keeps a light brake at standstill
    taper = max(float(np.sqrt(cfg.jerk_max * max(ego.vx, 0.0))), _HOLD_A)
    return Control(delta, max(ax, -lim, -taper))


def bridge_stop(
    last: ActuatorCommand, speed: float, decel: float, dt: float, cfg: FallbackConfig
) -> ActuatorCommand:
    """Late-command stop (A11): steering slewed to straight at the L3 rate, brake for -decel via the actuation map."""
    p = VehicleParams()
    f = float(np.interp(abs(speed), p.steer_curve_v, p.steer_curve_k))
    step = _DDELTA * dt / DT / (p.max_steer_wheel * f)  # the L3 steering slew in command units
    steer = float(np.clip(0.0, last.steer - step, last.steer + step))
    # shortcut: default VehicleParams/LongitudinalMap (the bridge carries no vehicle files), upgrade if they vary
    brake = control_to_actuator(Control(0.0, -decel), speed, p, LongitudinalMap())
    return ActuatorCommand(steer, brake.throttle, brake.brake)


_stop = controlled_stop  # step's `controlled_stop` argument shadows the function


class FallbackSelector:
    def __init__(self, params: VehicleParams, cfg: FallbackConfig) -> None:
        self.params, self.cfg = params, cfg
        self.level, self.fails, self.clean, self.clean_miss, self.force_l2 = 0, 0, 0, 0, False
        self.misses: deque[bool] = deque(maxlen=cfg.misses_window)
        self.last = Control(0.0, 0.0)  # what the last step returned
        self.pi = PiState()
        self.v_lim: float | None = None  # speed cap ramp while in L2
        vg = np.arange(2.0, 31.0)
        self.gains = (vg, np.array([lqr_gains(params, cfg, v) for v in vg])) if cfg.l2 == "lqr" else None

    def step(
        self, *, result: MPCResult | None, compute_s: float, traj_age_s: float | None, ego: EgoState,
        mu_hat: float, traj: LocalTrajectory | None, route: Route | None, controlled_stop: bool = False,
    ) -> tuple[int, Control]:  # fmt: skip
        """`result` None means the solver raised. Level 0..3 (3 includes L3b)."""
        c = self.cfg
        ok = (
            result is not None
            and result.status in _OK
            and np.isfinite([result.control.delta, result.control.ax]).all()
        )
        late = compute_s > c.d_hard_s
        fail = not ok or late
        self.fails = self.fails + 1 if fail else 0
        self.misses.append(late)
        if not self.force_l2 and sum(self.misses) >= c.misses_to_l2:
            self.force_l2, self.clean_miss = True, 0
        elif self.force_l2:
            self.clean_miss = 0 if fail else self.clean_miss + 1
            self.force_l2 = self.clean_miss < c.clean_after_miss
        stale = traj_age_s is not None and traj_age_s > c.traj_stale_s
        # clean = a good solve with no reason to be in a fallback; the return to L0 counts these
        self.clean = 0 if fail or stale or controlled_stop else self.clean + 1
        want_l2 = self.fails >= c.fail_to_l2 or (result is not None and result.status == "fallback_brake")
        if controlled_stop or stale or ((want_l2 or self.force_l2) and traj is None):
            level = 3
        elif want_l2 or self.force_l2:
            level = 2
        elif fail:
            level = 1
        else:
            level = 0
        if level < 2 <= self.level and self.clean < c.clean_to_l0:
            level = self.level  # L2/L3 hand back only after clean_to_l0 clean solves
        self.level = level
        if level != 2:
            self.v_lim = None
        if level <= 1:
            u = result.control if result is not None and self._finite(result) else self.last
        elif level == 2:
            u = self._l2(ego, traj, mu_hat)
        else:
            u = _stop(ego, route, self.last, mu_hat, c, self.params)
        if (
            level >= 2 and ok and result.control.ax < u.ax
        ):  # a held fallback never brakes weaker than a solved MPC
            u = Control(u.delta, result.control.ax)
        self.last = u
        return level, u

    @staticmethod
    def _finite(result: MPCResult) -> bool:
        return bool(np.isfinite([result.control.delta, result.control.ax]).all())

    def _l2(self, ego, traj: LocalTrajectory, mu_hat: float) -> Control:
        c, p = self.cfg, self.params
        if c.l2 == "lqr":
            steer = lqr(ego, traj, p, self.gains)
        else:
            steer = stanley(ego, traj, p.a, c) if c.l2 == "stanley" else pure_pursuit(ego, traj, p.L, p.b, c)
        tq = float(np.clip(ego.t - traj.t0, traj.t[0], traj.t[-1]))
        v_ref, a_ref, kappa = (float(np.interp(tq, traj.t, f)) for f in (traj.v, traj.a, traj.kappa))
        self.v_lim = max(c.l2_v_cap, (ego.vx if self.v_lim is None else self.v_lim) - c.l2_decel * DT)
        if v_ref > self.v_lim:
            v_ref, a_ref = self.v_lim, 0.0
        ax, self.pi = speed_pi(self.pi, ego, v_ref, a_ref, mu_hat, kappa, c)
        if (
            c.l2_ff and c.l2 != "lqr"
        ):  # delta = kappa (L + K_us v^2); pure pursuit already carries the kappa L part
            k_us = p.m / p.L * (p.b / p.Cf - p.a / p.Cr)
            steer += kappa * ((0.0 if c.l2 == "pure_pursuit" else p.L) + k_us * ego.vx**2)
        k_us = p.m / p.L * (p.b / p.Cf - p.a / p.Cr)
        grip = c.l2_ay_frac * max(mu_hat, c.mu_floor) * G * (p.L + k_us * ego.vx**2) / max(ego.vx, 1.0) ** 2
        lim = min(p.max_steer, grip)  # steady-state ay = v^2 delta / (L + K_us v^2)
        delta = float(np.clip(_slew(steer, self.last.delta), -lim, lim))
        return Control(delta, ax)
