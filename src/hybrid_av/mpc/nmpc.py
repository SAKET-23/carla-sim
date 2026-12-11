"""NMPC model: Pacejka dynamic bicycle written once as CasADi expressions."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from hybrid_av.geometry import unwrap_near
from hybrid_av.mpc.cbf import cbf_rows
from hybrid_av.mpc.constraints import G, select_specs, spec_rows, specs_from_reference
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, MPCResult, Reference, _yield_unavoidable
from hybrid_av.mpc.corridor import resample_predictions
from hybrid_av.mpc.qp import ACTIVE_TOL, ACTIVE_Y_TOL, DIAG_FAMILIES
from hybrid_av.safety.fallback import FallbackConfig, _pursuit
from hybrid_av.types import ConstraintSpec, Control, Corridor, EgoState, ObjectState, PredictedObject
from hybrid_av.vehicle.dynamics import TAU_KIN, V_BLEND_LO, V_FLOOR_EPS, V_KIN_SWITCH, rk4_step
from hybrid_av.vehicle.params import TyreParams, VehicleParams, stiffness_to_B

_log = logging.getLogger(__name__)

try:
    import casadi as ca
except ImportError:  # the nmpc extra is optional; NMPCConfig stays importable (tests/test_config.py)
    ca = None


@dataclass
class CasadiModel:
    f: ca.Function  # (x8, u2, p) -> xdot8; x8 = [X, Y, psi, vx, vy, r, delta, ax], u = [ddelta, jx]
    nx: int = 8
    nu: int = 2
    np: int = 1  # p = [mu]
    ay_tyre: ca.Function | None = None  # (x8, mu) -> lateral tyre force / m, the "tyre" friction-ellipse mode


def build_model(params: VehicleParams | None = None, tyre: TyreParams | None = None) -> CasadiModel:
    p, t = params or VehicleParams(), tyre or TyreParams()
    x, u, mu = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("mu")
    psi, vx, vy, r, delta, ax = (x[i] for i in range(2, 8))
    v = 0.5 * (vx + ca.sqrt(vx * vx + V_FLOOR_EPS**2))
    af = delta - ca.atan2(vy + p.a * r, v)
    ar = -ca.atan2(vy - p.b * r, v)
    Bf = stiffness_to_B(t.C_alpha_f, t.C, t.D, t.Fzf)
    Br = stiffness_to_B(t.C_alpha_r, t.C, t.D, t.Fzr)
    fyf = mu * t.Fzf * t.D * ca.sin(t.C * ca.atan(Bf * af))
    fyr = mu * t.Fzr * t.D * ca.sin(t.C * ca.atan(Br * ar))
    cd = ca.cos(delta)
    dyn = ca.vertcat(
        ax + r * vy,
        (fyf * cd + fyr) / p.m - r * vx,
        (p.a * fyf * cd - p.b * fyr) / p.Iz,
    )
    r_kin = vx * ca.tan(delta) / p.L
    kin = ca.vertcat(ax, (p.b * r_kin - vy) / TAU_KIN, (r_kin - r) / TAU_KIN)
    s = (vx - V_BLEND_LO) / (V_KIN_SWITCH - V_BLEND_LO)
    w = ca.if_else(s <= 0, 0, ca.if_else(s >= 1, 1, s * s * (3 - 2 * s)))
    rates = (1 - w) * kin + w * dyn  # [vx_dot, vy_dot, r_dot]
    xd = ca.vertcat(
        vx * ca.cos(psi) - vy * ca.sin(psi),
        vx * ca.sin(psi) + vy * ca.cos(psi),
        r,
        rates,
        u,
    )
    ay = (fyf * cd + fyr) / p.m
    return CasadiModel(
        ca.Function("f_pacejka", [x, u, mu], [xd]), ay_tyre=ca.Function("ay_tyre", [x, mu], [ay])
    )


@dataclass
class NMPCConfig:
    N: int = 30
    dt: float = 0.05
    grid: Literal["uniform", "nonuniform"] = "uniform"  # nonuniform: 10 x dt then N-10 x 2 dt
    nlp: Literal["sqp_rti", "sqp"] = "sqp_rti"
    friction_margin: float = 0.85
    c_x: float = 1.0
    c_y: float = 1.0
    ay_mode: Literal["vxr", "tyre"] = "vxr"
    J: int = 8
    w_slack_obstacle: float = 1e5
    w_slack_corridor: float = 1e4
    w_slack_friction: float = 1e4
    delta_max: float = 0.70
    ddelta_max: float = 0.15  # rad per dt
    ax_min: float = -4.5
    ax_max: float = 2.5
    jerk_max: float = 12.0  # first proposal, N-05 may retune
    w_lat: float = 20.0  # cost weights copy MPCConfig
    w_lon: float = 2.0
    w_psi: float = 10.0
    w_v: float = 1.0
    w_r: float = 0.5
    R: tuple[float, float] = (1.0, 0.5)  # [delta, ax]
    R_delta: tuple[float, float] = (50.0, 1.0)  # per-step change of [delta, ax], applied as (u dt)^2
    init_iters: int = 5  # SQP iterations of a cold start or re-initialisation (acados)
    init_step: float = (
        0.7  # step length of those iterations; 1.0 limit-cycles on hard states (200-state test)
    )
    reinit_jump: float = (
        1.0  # m, reference-to-prediction distance (or rad of heading) that forces a re-initialisation
    )
    obstacle_margin: float = 1.0  # m added to half-widths in the object rows (as MPCConfig)
    state_lpf_tau: float = 0.0  # s, first-order low-pass on the measured vy, r before the solve (0 = off; C3: CARLA's r chatters at 6-10 Hz)
    steer_tau: float = 0.0  # s, steering actuator lag the stack compensates (AutonomyStack, F4); 0 = none
    standstill_hold: bool = (
        False  # C5: at standstill with a stop asked for, hold the brake without calling the solver
    )
    terminal_stop: bool = True  # v_N <= v_cap while a yield row is active (control-1 4.3)
    a_comfort: float = 3.0
    spec_prob_min: float = 0.15
    yield_slack_brake: float = 0.3  # m of yield-row slack that requests a planned stop on the next tick
    cbf: Literal["off", "substitution", "extra_state"] = (
        "off"  # N-06 variant, acados only; extra_state is not built
    )
    cbf_gamma: float = 0.3


_NLP_CACHE: dict = {}
_L2 = 1e2  # quadratic slack weight next to the L1 weights; 1.0 made HPIPM stall (MINSTEP) on a violated yield row
_LOCK_DELTA = 0.01  # rad, steering bound while a yield row is in slack (as the LTV)
_NO_ROW = np.array([0.0, 0.0, 1.0])  # neutral row 0 x <= 1
_BIG = 1e6  # lower bound of the one-sided soft rows
_V_FREE = 1e3  # m/s, terminal speed bound when no yield row is active
_OK = {"Solve_Succeeded": "solved", "Solved_To_Acceptable_Level": "solved_inaccurate"}


def _near(v: float, lb: float, ub: float) -> bool:
    return min(abs(v - lb), abs(v - ub)) <= ACTIVE_TOL


def _dts(cfg: NMPCConfig) -> np.ndarray:
    if cfg.grid == "uniform":
        return np.full(cfg.N, cfg.dt)
    return np.array([cfg.dt] * 10 + [2 * cfg.dt] * (cfg.N - 10))


def _ellipse(cfg: NMPCConfig, model: CasadiModel, x, mu, cx, cy):
    """(a_x / (c_x mu g))^2 + (a_y / (c_y mu g))^2, a_x the commanded state, a_y = v_x r or the tyre force / m."""
    ay = x[3] * x[5] if cfg.ay_mode == "vxr" else model.ay_tyre(x, mu)
    return (x[7] / (cx * mu * G)) ** 2 + (ay / (cy * mu * G)) ** 2


def _row_weights(cfg: NMPCConfig) -> np.ndarray:
    return np.array([cfg.w_slack_obstacle] * cfg.J + [cfg.w_slack_corridor] * 2)


def _build_nlp(model: CasadiModel, cfg: NMPCConfig) -> dict:
    N, dts, J2 = cfg.N, _dts(cfg), cfg.J + 2
    X = ca.SX.sym("X", 8, N + 1)
    U = ca.SX.sym("U", 2, N)
    S = ca.SX.sym("S", J2, N)  # object and corridor row slacks
    Sf, St = ca.SX.sym("Sf", N), ca.SX.sym("St")  # friction and terminal-speed slacks
    x0, mu, R = ca.SX.sym("x0", 8), ca.SX.sym("mu"), ca.SX.sym("ref", 5, N + 1)
    RW, vcap = ca.SX.sym("rows", 3 * J2, N), ca.SX.sym("vcap")
    w_row = _row_weights(cfg)
    cost, gaps, ineq = 0, [X[:, 0] - x0], []
    for k in range(N):
        h = dts[k] / 2  # RK4, 2 steps per interval
        x = X[:, k]
        for _ in range(2):
            k1 = model.f(x, U[:, k], mu)
            k2 = model.f(x + h / 2 * k1, U[:, k], mu)
            k3 = model.f(x + h / 2 * k2, U[:, k], mu)
            k4 = model.f(x + h * k3, U[:, k], mu)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        gaps.append(X[:, k + 1] - x)
        n = k + 1
        xr, yr, pr, vr, kr = (R[i, n] for i in range(5))
        dX, dY = X[0, n] - xr, X[1, n] - yr
        e_lat = -ca.sin(pr) * dX + ca.cos(pr) * dY
        e_lon = ca.cos(pr) * dX + ca.sin(pr) * dY
        cost += (
            cfg.w_lat * e_lat**2 + cfg.w_lon * e_lon**2 + cfg.w_psi * (X[2, n] - pr) ** 2
            + cfg.w_v * (X[3, n] - vr) ** 2 + cfg.w_r * (X[5, n] - vr * kr) ** 2
            + cfg.R[0] * X[6, n] ** 2 + cfg.R[1] * X[7, n] ** 2
            + cfg.R_delta[0] * (U[0, k] * dts[k]) ** 2 + cfg.R_delta[1] * (U[1, k] * dts[k]) ** 2
        )  # fmt: skip
        for r in range(J2):  # a X + b Y - c - s <= 0
            a, b, c = RW[3 * r, k], RW[3 * r + 1, k], RW[3 * r + 2, k]
            ineq.append(a * X[0, n] + b * X[1, n] - c - S[r, k])
            cost += w_row[r] * S[r, k] + 0.5 * _L2 * S[r, k] ** 2
        ineq.append(_ellipse(cfg, model, X[:, n], mu, cfg.c_x, cfg.c_y) - cfg.friction_margin**2 - Sf[k])
        cost += cfg.w_slack_friction * Sf[k] + 0.5 * _L2 * Sf[k] ** 2
    ineq.append(X[3, N] - vcap - St)
    cost += cfg.w_slack_obstacle * St + 0.5 * _L2 * St**2
    w = ca.vertcat(ca.vec(X), ca.vec(U), ca.vec(S), Sf, St)
    p = ca.vertcat(x0, mu, ca.vec(R), ca.vec(RW), vcap)
    solver = ca.nlpsol(
        "nmpc", "ipopt", {"x": w, "f": cost, "g": ca.vertcat(*gaps, *ineq), "p": p},
        {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.bound_relax_factor": 0.0},
    )  # fmt: skip
    nx, ns = 8 * (N + 1), J2 * N + N + 1
    lbw, ubw = np.full(nx + 2 * N + ns, -np.inf), np.full(nx + 2 * N + ns, np.inf)
    lbw[nx + 2 * N :] = 0.0
    lbw[6:nx:8], ubw[6:nx:8] = -cfg.delta_max, cfg.delta_max
    lbw[7:nx:8], ubw[7:nx:8] = cfg.ax_min, cfg.ax_max
    lbw[nx + 1 : nx + 2 * N : 2], ubw[nx + 1 : nx + 2 * N : 2] = -cfg.jerk_max, cfg.jerk_max
    lbw[nx : nx + 2 * N : 2], ubw[nx : nx + 2 * N : 2] = -cfg.ddelta_max / cfg.dt, cfg.ddelta_max / cfg.dt
    n_g = 8 * (N + 1)
    lbg = np.concatenate([np.zeros(n_g), np.full(len(ineq), -np.inf)])
    ubg = np.zeros(n_g + len(ineq))
    return {"solver": solver, "lbw": lbw, "ubw": ubw, "lbg": lbg, "ubg": ubg, "model": model}


_HOLD_V = 0.3  # m/s, |vx| below this counts as stopped
_HOLD_STOP_DIST = 2.0  # m, a yield row this close (or less) asks to stay stopped


def should_hold(vx: float, ref_v: np.ndarray, stop_dist: float | None, cfg: NMPCConfig) -> bool:
    """Stopped and the reference asks to stay so: ref.v ~ 0 over the first third of the horizon, or a yield row within _HOLD_STOP_DIST."""
    if abs(vx) >= _HOLD_V:
        return False
    return bool(ref_v[: cfg.N // 3].max() < 0.1 or (stop_dist is not None and stop_dist <= _HOLD_STOP_DIST))


def lowpass_vy_r(ego: EgoState, mem: tuple[float, float] | None, tau: float, dt: float):
    """First-order low-pass on the measured lateral velocity and yaw rate (the only chattering states); the first sample passes."""
    if mem is not None:
        a = dt / (tau + dt)
        ego = dataclasses.replace(ego, vy=mem[0] + a * (ego.vy - mem[0]), r=mem[1] + a * (ego.r - mem[1]))
    return ego, (ego.vy, ego.r)


def solve_ipopt(
    model: CasadiModel,
    cfg: NMPCConfig,
    tyre: TyreParams,  # the tyre is already inside `model`; kept for the contract
    x0: np.ndarray,
    ref: Reference,
    mu: float,
    warm: np.ndarray | None = None,  # flat primal guess [X.ravel(), U.ravel()], e.g. the previous solution
    rows: np.ndarray | None = None,  # (N, J + 2, 3) object then corridor rows [a, b, c]; default all neutral
    vcap: float = _V_FREE,
    delta_cap: np.ndarray
    | None = None,  # (N,) steering bound at nodes 1..N (a locked steering), default delta_max
    slack_out: dict | None = None,  # receives "rows" (N, J + 2), "friction" (N,), "terminal" of the solution
) -> tuple[np.ndarray, np.ndarray, str]:
    key = (id(model), repr(cfg))
    if key not in _NLP_CACHE or _NLP_CACHE[key]["model"] is not model:
        _NLP_CACHE[key] = _build_nlp(model, cfg)
    nlp, N = _NLP_CACHE[key], cfg.N
    if warm is None:
        Xg, Ug = np.empty((N + 1, 8)), np.zeros((N, 2))
        Xg[0] = x0
        for k, h in enumerate(_dts(cfg)):
            Xg[k + 1] = Xg[k] + h * np.asarray(model.f(Xg[k], Ug[k], mu)).ravel()
        warm = np.concatenate([Xg.ravel(), Ug.ravel()])
    J2 = cfg.J + 2
    rows = np.tile(_NO_ROW, (N, J2, 1)) if rows is None else rows
    p = np.concatenate(
        [
            x0,
            [mu],
            np.vstack([ref.x, ref.y, ref.psi, ref.v, ref.kappa]).ravel(order="F"),
            rows.ravel(),
            [vcap],
        ]
    )
    nx = 8 * (N + 1)
    warm = np.concatenate([warm, np.zeros(len(nlp["lbw"]) - len(warm))])  # slacks start at 0
    lbw, ubw = nlp["lbw"].copy(), nlp["ubw"].copy()
    lbw[:8] = ubw[:8] = x0
    if delta_cap is not None:
        lbw[14:nx:8], ubw[14:nx:8] = -delta_cap, delta_cap
    ubw[nx + 2 * N : nx + 2 * N + J2 * N] = np.where(
        rows[..., :2].any(-1), np.inf, 0.0
    ).ravel()  # a neutral row needs no slack
    ubw[-1] = np.inf if vcap < _V_FREE else 0.0
    res = nlp["solver"](x0=warm, p=p, lbx=lbw, ubx=ubw, lbg=nlp["lbg"], ubg=nlp["ubg"])
    w = np.asarray(res["x"]).ravel()
    status = nlp["solver"].stats()["return_status"]
    if slack_out is not None:
        s = w[nx + 2 * N :]
        slack_out.update(rows=s[: J2 * N].reshape(N, J2), friction=s[J2 * N : -1], terminal=s[-1])
    return w[:nx].reshape(N + 1, 8), w[nx : nx + 2 * N].reshape(N, 2), status


def to_legacy(x8: np.ndarray) -> np.ndarray:
    """(..., 8) [X, Y, psi, vx, vy, r, delta, ax] -> (..., 6) [vx, vy, r, X, Y, psi]."""
    return np.asarray(x8)[..., [3, 4, 5, 0, 1, 2]]


def make_acados_solver(cfg: NMPCConfig, tyre: TyreParams, params: VehicleParams):
    """SQP-RTI + HPIPM over the same model and cost as `_build_nlp`; generated code goes to build/acados/ (ignored)."""
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

    if cfg.grid != "uniform":
        raise ValueError("the acados solver supports the uniform grid only (nonuniform comes with N-05)")
    N, dt = cfg.N, cfg.dt
    f = build_model(params, tyre).f
    if cfg.cbf == "extra_state":
        raise NotImplementedError("cbf='extra_state': the A4 spike chose substitution")
    J, nc = cfg.J, cfg.cbf == "substitution"
    x, u, xdot = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("xdot", 8)
    p = ca.SX.sym("p", 8 + 5 * J * nc)  # + per slot [a1, b1, a0, b0, c] of cbf_rows
    xr, yr, pr, vr, kr = (
        p[i] for i in range(5)
    )  # p = (X_ref, Y_ref, psi_ref, v_ref, kappa_ref, mu, c_x, c_y)
    dX, dY = x[0] - xr, x[1] - yr
    ys = ca.vertcat(
        -ca.sin(pr) * dX + ca.cos(pr) * dY, ca.cos(pr) * dX + ca.sin(pr) * dY, x[2] - pr,
        x[3] - vr, x[5] - vr * kr, x[6], x[7],
    )  # fmt: skip
    m = AcadosModel()
    m.name = "nmpc_" + hashlib.sha1(repr((cfg, tyre, params)).encode()).hexdigest()[:10]
    m.x, m.u, m.xdot, m.p = x, u, xdot, p
    m.f_expl_expr = f(x, u, p[5])
    m.f_impl_expr = xdot - m.f_expl_expr
    m.cost_y_expr = ca.vertcat(ys, u[0] * dt, u[1] * dt)
    m.cost_y_expr_e = ys
    m.con_h_expr = m.con_h_expr_e = ca.vertcat(_ellipse(cfg, build_model(params, tyre), x, p[5], p[6], p[7]))
    if nc:  # substitution: a1 p(x+) + a0 p(x) - c <= 0 with x+ one RK4 step of the model (h_{k+1} >= (1-gamma) h_k)
        mu, h = p[5], cfg.dt / 2
        xn = x
        for _ in range(2):
            k1 = f(xn, u, mu)
            k2 = f(xn + h / 2 * k1, u, mu)
            k3 = f(xn + h / 2 * k2, u, mu)
            k4 = f(xn + h * k3, u, mu)
            xn = xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q = [p[8 + 5 * j : 13 + 5 * j] for j in range(J)]
        m.con_h_expr = ca.vertcat(
            m.con_h_expr, *(c[0] * xn[0] + c[1] * xn[1] + c[2] * x[0] + c[3] * x[1] - c[4] for c in q)
        )
    w = [cfg.w_lat, cfg.w_lon, cfg.w_psi, cfg.w_v, cfg.w_r, *cfg.R]
    ocp = AcadosOcp()
    ocp.model = m
    ocp.parameter_values = np.zeros(8 + 5 * J * nc)
    ocp.parameter_values[8 + 4 :: 5] = 1.0  # neutral cbf rows
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W, ocp.cost.W_e = 2 * np.diag([*w, *cfg.R_delta]), 2 * np.diag(w)  # acados cost is 1/2 y'Wy
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(9), np.zeros(7)
    ocp.constraints.x0 = np.zeros(8)
    ocp.constraints.idxbx = ocp.constraints.idxbx_e = np.array([6, 7])
    ocp.constraints.lbx = ocp.constraints.lbx_e = np.array([-cfg.delta_max, cfg.ax_min])
    ocp.constraints.ubx = ocp.constraints.ubx_e = np.array([cfg.delta_max, cfg.ax_max])
    # object + corridor rows (per-stage C, ug set at run time; stage 0 stays neutral: x0 is fixed) and, at N, the speed bound
    J2 = cfg.J + 2
    ocp.constraints.C, ocp.constraints.D = np.zeros((J2, 8)), np.zeros((J2, 2))
    ocp.constraints.lg, ocp.constraints.ug = np.full(J2, -_BIG), np.ones(J2)
    ocp.constraints.C_e = np.zeros((J2 + 1, 8))
    ocp.constraints.lg_e, ocp.constraints.ug_e = np.full(J2 + 1, -_BIG), np.ones(J2 + 1)
    ocp.constraints.lh_e, ocp.constraints.uh_e = np.array([-1.0]), np.array([cfg.friction_margin**2])
    ocp.constraints.lh = np.array([-1.0, *np.full(J * nc, -_BIG)])
    ocp.constraints.uh = np.array([cfg.friction_margin**2, *np.zeros(J * nc)])
    ocp.constraints.idxsg, ocp.constraints.idxsg_e = np.arange(J2), np.arange(J2 + 1)
    ocp.constraints.idxsh, ocp.constraints.idxsh_e = np.arange(1 + J * nc), np.array([0])
    z_g = np.concatenate([_row_weights(cfg), [cfg.w_slack_friction], np.full(J * nc, cfg.w_slack_obstacle)])
    z_e = np.concatenate([_row_weights(cfg), [cfg.w_slack_obstacle, cfg.w_slack_friction]])
    ocp.cost.zl, ocp.cost.zu, ocp.cost.Zl, ocp.cost.Zu = (
        z_g,
        z_g,
        np.full(len(z_g), _L2),
        np.full(len(z_g), _L2),
    )
    ocp.cost.zl_0, ocp.cost.zu_0 = z_g[:J2], z_g[:J2]  # node 0 has the rows but no ellipse (x0 is fixed)
    ocp.cost.Zl_0, ocp.cost.Zu_0 = np.full(J2, _L2), np.full(J2, _L2)
    ocp.cost.zl_e, ocp.cost.zu_e = z_e, z_e
    ocp.cost.Zl_e = ocp.cost.Zu_e = np.full(J2 + 2, _L2)
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = -np.array([cfg.ddelta_max / dt, cfg.jerk_max])
    ocp.constraints.ubu = np.array([cfg.ddelta_max / dt, cfg.jerk_max])
    o = ocp.solver_options
    o.N_horizon, o.tf = N, N * dt
    o.cost_scaling = np.ones(N + 1)  # the IPOPT cost has no dt weighting
    o.integrator_type, o.sim_method_num_stages, o.sim_method_num_steps = (
        "ERK",
        4,
        2,
    )  # RK4, 2 steps per interval
    o.qp_solver, o.hessian_approx, o.nlp_solver_type = "PARTIAL_CONDENSING_HPIPM", "GAUSS_NEWTON", "SQP_RTI"
    # per process: acados regenerates and recompiles (json included) on every build; parallel workers must not share it
    out = Path(__file__).resolve().parents[3] / "build/acados" / f"{m.name}_{os.getpid()}"
    out.mkdir(parents=True, exist_ok=True)
    ocp.code_export_directory = str(out / "c_generated_code")
    return AcadosOcpSolver(ocp, verbose=False)


class BicycleNMPC:
    def __init__(
        self,
        params: VehicleParams,
        tyre: TyreParams,
        cfg: NMPCConfig,
        backend: Literal["acados", "ipopt"] = "acados",
    ) -> None:
        if backend not in ("acados", "ipopt"):
            raise ValueError(f"unknown backend {backend!r}")
        if cfg.cbf != "off" and backend != "acados":
            raise ValueError("the CBF variant is built for the acados backend only")
        self.params, self.tyre, self.cfg = params, tyre, cfg
        self.model = build_model(params, tyre)
        self._solver = make_acados_solver(cfg, tyre, params) if backend == "acados" else None
        self._mc = MPCConfig(  # the fields spec_rows and specs_from_reference read
            dt=cfg.dt,
            max_obstacles=cfg.J,
            obstacle_margin=cfg.obstacle_margin,
            spec_prob_min=cfg.spec_prob_min,
        )
        self.osqp_times = (0.0, 0.0)  # (preparation, feedback) s of the last acados tick, read by bench_mpc
        self.diagnostics = (
            False  # on (acados): MPCResult.diag holds HPIPM iterations and active rows per family
        )
        self._iter, self._diag = 0, None
        self.reset()

    def reset(self) -> None:
        self._u_applied = np.zeros(2)  # [delta, ax] commanded last tick
        self._lpf: tuple[float, float] | None = None  # filtered (vy, r), state_lpf_tau
        self._warm: np.ndarray | None = None  # IPOPT primal guess
        self._X: np.ndarray | None = None  # last (shifted on a fallback) plan, (N+1, 8)
        self._fails = 0
        self._reinit = True  # acados: the next tick runs the multi-iteration start
        self._U: np.ndarray | None = None  # last solution's inputs, (N, 2)
        self._brake_next = False  # yield-row backstop for the next tick
        self._yield_line: dict[tuple[int, int], np.ndarray] = {}  # read by BicycleMPC._hold_yield_lines
        self._dirty = False  # acados: non-neutral rows or steering bounds sit in the solver
        self._ctx = (
            np.tile(_NO_ROW, (self.cfg.N, self.cfg.J + 2, 1)),
            _V_FREE,
            np.full(self.cfg.N, self.cfg.delta_max),
        )
        self._slack = self._no_slack()
        self.last_rows = (
            None  # (N, J, 3) object rows of the last solve, [a, b, c] with a X + b Y <= c + slack
        )

    def notify_applied(self, control: Control) -> None:
        """A fallback level commanded `control`: the next solve starts from it (the IPOPT warm start has no input to overwrite)."""
        self._u_applied = np.array([control.delta, control.ax])

    # --- acados ---------------------------------------------------------
    def _stage_params(self, ref: Reference, mu: float) -> np.ndarray:
        n = self.cfg.N + 1
        P = np.column_stack(
            [ref.x, ref.y, ref.psi, ref.v, ref.kappa, np.full(n, mu), np.full(n, self.cfg.c_x), np.full(n, self.cfg.c_y)]
        )  # fmt: skip
        if self.cfg.cbf == "off":
            return P
        J = self.cfg.J
        C = np.tile(
            [0.0, 0.0, 0.0, 0.0, 1.0], (n, J, 1)
        )  # node k couples rows k and k + 1: stages 1..N-1 only
        C[1:-1] = cbf_rows(self._ctx[0][:, :J], self.cfg.cbf_gamma)
        return np.hstack([P, C.reshape(n, 5 * J)])

    def _cold(self, x0: np.ndarray, ref: Reference, mu: float) -> tuple[np.ndarray, np.ndarray, int]:
        """init_iters SQP iterations from a kinematic roll-out at the reference speed with pure-pursuit steering."""
        s, c, p = self._solver, self.cfg, self.params
        ego = EgoState(0.0, x0[0], x0[1], x0[2], x0[3], x0[4], x0[5])
        delta = float(
            np.clip(_pursuit(ego, ref.x, ref.y, p.L, p.b, FallbackConfig()), -c.delta_max, c.delta_max)
        )
        Xg = np.tile(x0, (c.N + 1, 1))
        for k in range(c.N):
            v, psi = ref.v[k + 1], Xg[k, 2]
            r = v * np.tan(delta) / p.L
            Xg[k + 1] = [Xg[k, 0] + v * np.cos(psi) * c.dt, Xg[k, 1] + v * np.sin(psi) * c.dt, psi + r * c.dt, v, 0.0, r, delta, 0.0]  # fmt: skip
        s.reset()
        self._apply()
        for k, pk in enumerate(self._stage_params(ref, mu)):
            s.set(k, "p", pk)
            s.set(k, "x", Xg[k])
            if k < c.N:
                s.set(k, "u", np.zeros(2))
        s.set(0, "lbx", x0), s.set(0, "ubx", x0)
        s.options_set("rti_phase", 0)
        s.options_set("globalization_fixed_step_length", c.init_step)
        st = 0
        for _ in range(c.init_iters):
            st = s.solve()
            self._count_iter()
            if st != 0:
                break
        s.options_set("globalization_fixed_step_length", 1.0)
        return self._read(), np.array([s.get(k, "u") for k in range(c.N)]), st

    def _no_slack(self) -> dict:
        return {
            "rows": np.zeros((self.cfg.N, self.cfg.J + 2)),
            "friction": np.zeros(self.cfg.N),
            "terminal": 0.0,
        }

    def _apply(self) -> None:
        """Write this tick's rows (self._ctx) into the solver: per-stage C and ug, the node-N speed row and the steering bounds."""
        s, c = self._solver, self.cfg
        rows, vcap, cap = self._ctx
        J2 = c.J + 2
        for n in range(1, c.N + 1):
            term = n == c.N
            C, ug = np.zeros((J2 + term, 8)), rows[n - 1, :, 2]
            C[:J2, :2] = rows[n - 1, :, :2]
            if term:
                C[J2, 3], ug = 1.0, np.append(ug, vcap)
            s.constraints_set(n, "C", C, api="new"), s.constraints_set(n, "ug", ug)
            s.constraints_set(n, "lbx", np.array([-cap[n - 1], c.ax_min]))
            s.constraints_set(n, "ubx", np.array([cap[n - 1], c.ax_max]))

    def _read_slack(self) -> dict:
        s, c = self._solver, self.cfg
        J2 = c.J + 2
        rows, fric = np.zeros((c.N, J2)), np.zeros(c.N)
        for n in range(1, c.N + 1):
            su = np.maximum(s.get(n, "su"), 0.0)  # [g rows (+ the speed row at N), h]
            rows[n - 1], fric[n - 1] = su[:J2], su[-1] if n == c.N else su[J2]
        return {"rows": rows, "friction": fric, "terminal": float(su[J2])}

    def _count_iter(self) -> None:
        if self.diagnostics:
            self._iter += int(
                np.sum(self._solver.get_stats("qp_iter"))
            )  # RTI: one QP; the cold start sums its SQP steps

    def _active_rows(self, mu: float, X: np.ndarray, U: np.ndarray, ok: bool) -> dict[str, int]:
        """Active rows per family over nodes 1..N: primal |value - bound| <= ACTIVE_TOL, dual |lam| > ACTIVE_Y_TOL.
        Families: steer = delta bound, ax = ax bound, rate = ddelta bound, fric = ellipse row, obs = object rows,
        other = jerk bound, corridor rows, terminal speed row. Slack bounds and the node-0 x0 equalities are not counted.
        shortcut: the CBF rows (cbf='substitution') are not counted, upgrade when a CBF run needs them."""
        c, J2 = self.cfg, self.cfg.J + 2
        act, dual = dict.fromkeys(DIAG_FAMILIES, 0), dict.fromkeys(DIAG_FAMILIES, 0)
        if ok:
            rows, vcap, cap = self._ctx
            nh = 1 + c.J * (c.cbf == "substitution")
            for n in range(1, c.N + 1):
                last = n == c.N
                nb, ng, nhn = 2 * (not last) + 2, J2 + last, 1 if last else nh
                lam = np.abs(np.asarray(self._solver.get(n, "lam")).ravel())
                lo, up = lam[: nb + ng + nhn], lam[nb + ng + nhn : 2 * (nb + ng + nhn)]
                d = lo + up  # per row: lower plus upper multiplier
                o = 0 if last else 2  # u bounds first (not at N), then x bounds, g rows, h rows
                x, u, tol = X[n], U[n] if not last else None, ACTIVE_TOL
                fam = {  # family -> (primal active, dual active)
                    "steer": (_near(x[6], -cap[n - 1], cap[n - 1]), d[o] > ACTIVE_Y_TOL),
                    "ax": (_near(x[7], c.ax_min, c.ax_max), d[o + 1] > ACTIVE_Y_TOL),
                }  # fmt: skip
                if not last:
                    fam["rate"] = (
                        _near(u[0], -c.ddelta_max / c.dt, c.ddelta_max / c.dt),
                        d[0] > ACTIVE_Y_TOL,
                    )
                a, b, cc = rows[n - 1, :, 0], rows[n - 1, :, 1], rows[n - 1, :, 2]
                val = a * x[0] + b * x[1] - cc  # a X + b Y <= c; the neutral row sits at -1
                ig = o + 2
                obs_p, obs_d = val[: c.J] >= -tol, d[ig : ig + c.J] > ACTIVE_Y_TOL
                oth_p, oth_d = val[c.J :] >= -tol, d[ig + c.J : ig + J2] > ACTIVE_Y_TOL
                ell = float(_ellipse(c, self.model, x, mu, c.c_x, c.c_y))
                fric = (ell >= c.friction_margin**2 - tol, d[ig + ng : ig + ng + 1] > ACTIVE_Y_TOL)
                p_oth = [x[3] - vcap >= -tol] if last and vcap < _V_FREE else []
                d_oth = [d[ig + J2] > ACTIVE_Y_TOL] if last else []
                if not last:  # jerk bound
                    p_oth.append(_near(u[1], -c.jerk_max, c.jerk_max))
                    d_oth.append(d[1] > ACTIVE_Y_TOL)
                for k, (p, q) in {**fam, "fric": fric}.items():
                    act[k] += int(np.any(p))
                    dual[k] += int(np.any(q))
                act["obs"] += int(obs_p.sum())
                dual["obs"] += int(obs_d.sum())
                act["other"] += int(oth_p.sum()) + int(sum(p_oth))
                dual["other"] += int(oth_d.sum()) + int(sum(d_oth))
        return {**{f"act_{f}": v for f, v in act.items()}, **{f"dual_{f}": v for f, v in dual.items()}}

    def _read(self) -> np.ndarray:
        return np.array([self._solver.get(k, "x") for k in range(self.cfg.N + 1)])

    def _acados(self, x0: np.ndarray, ref: Reference, mu: float) -> tuple[np.ndarray, np.ndarray, str]:
        s, c, P = self._solver, self.cfg, self._stage_params(ref, mu)
        rows, vcap, cap = self._ctx
        active = bool(rows[..., :2].any()) or vcap < _V_FREE or bool((cap < c.delta_max).any())
        X = self._X
        if not np.isfinite(x0).all():  # keep NaN out of the solver memory
            return np.full((c.N + 1, 8), np.nan), np.zeros((c.N, 2)), "nan_state"
        jump = X is not None and (
            np.hypot(ref.x[0] - X[1, 0], ref.y[0] - X[1, 1]) > c.reinit_jump
            or abs(x0[2] - X[1, 2]) > c.reinit_jump
        )
        self.osqp_times = (0.0, 0.0)
        self._iter = 0
        if X is None or self._reinit or jump:
            t = time.perf_counter()
            X, U, st = self._cold(x0, ref, mu)
            fb = time.perf_counter() - t
        elif (
            active or self._dirty
        ):  # this tick's rows are not the prepared ones: set everything fresh, prepare and solve
            t = time.perf_counter()
            Xs, Us = np.vstack([X[1:], X[-1:]]), np.vstack([self._U[1:], self._U[-1:]])
            for k in range(c.N + 1):
                s.set(k, "p", P[k]), s.set(k, "x", Xs[k])
                if k < c.N:
                    s.set(k, "u", Us[k])
            self._apply()
            s.set(0, "lbx", x0), s.set(0, "ubx", x0)
            s.options_set("rti_phase", 0)
            st = s.solve()
            self._count_iter()
            fb = time.perf_counter() - t
            X, U = self._read(), np.array([s.get(k, "u") for k in range(c.N)])
        else:
            t = time.perf_counter()
            s.set(0, "lbx", x0), s.set(0, "ubx", x0)
            s.options_set("rti_phase", 2)  # the preparation phase ran after the previous command
            st = s.solve()
            self._count_iter()
            fb = time.perf_counter() - t
            X, U = self._read(), np.array([s.get(k, "u") for k in range(c.N)])
        ok = st == 0 and np.isfinite(X).all() and np.isfinite(U).all()
        self._reinit = not ok
        self._dirty = active
        self._slack = self._read_slack() if ok else self._no_slack()
        if self.diagnostics:  # read before the preparation solve below overwrites the multipliers
            self._diag = {"iter": self._iter, "hit_cap": 0, **self._active_rows(mu, X, U, ok)}
        if (
            ok and not active
        ):  # shift the solution one node and linearise it now; the next tick only needs the feedback phase
            Ps = np.vstack([P[1:], 2 * P[-1] - P[-2]])
            Ps[-1, 3:5] = P[-1, 3:5]
            Xs, Us = np.vstack([X[1:], X[-1:]]), np.vstack([U[1:], U[-1:]])
            for k in range(c.N + 1):
                s.set(k, "p", Ps[k]), s.set(k, "x", Xs[k])
                if k < c.N:
                    s.set(k, "u", Us[k])
            s.options_set("rti_phase", 1)
            t = time.perf_counter()
            s.solve()
            self.osqp_times = (time.perf_counter() - t, fb)
        return X, U, "Solve_Succeeded" if ok else f"acados_{st}"

    # --- IPOPT ----------------------------------------------------------
    def _ipopt(self, x0: np.ndarray, ref: Reference, mu: float) -> tuple[np.ndarray, np.ndarray, str]:
        N = self.cfg.N
        warm = self._warm
        if warm is not None:  # the previous plan's heading may sit a lap away from the wrapped ego heading
            warm = warm.copy()
            warm[2 : 8 * (N + 1) : 8] += unwrap_near(warm[2], x0[2]) - warm[2]
        rows, vcap, cap = self._ctx
        slack = {}
        X, U, status = solve_ipopt(self.model, self.cfg, self.tyre, x0, ref, mu, warm, rows, vcap, cap, slack)
        ok = status in _OK and np.all(np.isfinite(X)) and np.all(np.isfinite(U))
        self._slack = slack if ok else self._no_slack()
        self._warm = (
            np.concatenate([np.vstack([X[1:], X[-1:]]).ravel(), np.vstack([U[1:], U[-1:]]).ravel()])
            if ok
            else None
        )
        return X, U, status

    def solve(
        self,
        ego: EgoState,
        ref: Reference,
        mu: float,
        obstacles: Sequence[ObjectState] = (),
        brake_request: bool = False,
        corridor: Corridor | None = None,
        predictions: Sequence[PredictedObject] = (),
        specs: Sequence[ConstraintSpec] | None = None,
    ) -> MPCResult:
        """specs=None: route mode, decisions from specs_from_reference. specs=() is an explicit decision with no rows."""
        t0 = time.perf_counter()
        c, N, J = self.cfg, self.cfg.N, self.cfg.J
        mu = max(mu, 1e-3)
        if c.state_lpf_tau > 0:
            ego, self._lpf = lowpass_vy_r(ego, self._lpf, c.state_lpf_tau, c.dt)
        s = rk4_step(ego.as_mpc_vector(), self._u_applied, self.params, c.dt)  # one-step delay compensation
        x0 = np.concatenate([s[3:6], s[0:3], self._u_applied])  # [X, Y, psi, vx, vy, r, delta, ax]
        shift = unwrap_near(ref.psi[0], x0[2]) - ref.psi[0]
        ref = Reference(ref.x, ref.y, ref.psi + shift, ref.v, ref.kappa, ref.s)
        # object rows: the side of every row comes from the specs (the LTV's rows, same functions), never from this solver's iterate
        dts = _dts(c)
        t_nodes = ego.t + np.cumsum(dts)
        if specs is None:
            specs = specs_from_reference(
                ref, obstacles, t_nodes, self._mc, self.params.length, self.params.width
            )
        specs = BicycleMPC._hold_yield_lines(self, list(specs), ref)
        pred = resample_predictions(
            predictions, ego.t, ego.t + c.dt + np.concatenate([[0.0], np.cumsum(dts)])
        )
        H = spec_rows(
            specs, ref, obstacles, t_nodes[0], t_nodes, self.params.length, self.params.width, self._mc, pred
        )
        slotted = select_specs(specs, ref, pred, J, c.spec_prob_min, obstacles, t_nodes - t_nodes[0], c.dt)
        yield_slots = [j for j, sp in enumerate(slotted) if sp.kind == "yield"]
        a_brk = min(-c.ax_min, c.friction_margin * mu * G)
        latched = self._brake_next and bool(yield_slots)
        # shortcut: _yield_unavoidable assumes the uniform grid; the nonuniform grid is IPOPT-only until N-05
        lock_steer = latched or _yield_unavoidable(H, yield_slots, to_legacy(x0), a_brk, c.dt)
        v_cap = _V_FREE
        if c.terminal_stop and yield_slots:  # control-1 4.3: can stop before the most restrictive yield row
            d_n = min(slotted[j].s_a for j in yield_slots) - ref.s[N]
            v_brk = x0[3] - a_brk * dts.sum()
            v_cap = max(np.sqrt(2 * c.a_comfort * max(d_n, 0.0)), v_brk)
            lock_steer = (
                lock_steer or v_cap == v_brk
            )  # a full-braking plan: steering would only ease the brake
        if brake_request or latched:
            ref = Reference(ref.x, ref.y, ref.psi, np.zeros_like(ref.v), ref.kappa, ref.s)
        if c.standstill_hold:
            stop = min(slotted[j].s_a for j in yield_slots) - ref.s[0] if yield_slots else None
            if should_hold(
                x0[3], ref.v, stop, c
            ):  # the QP returns MINSTEP here (C5); keep the state for the next real solve
                self._X, self._warm, self._fails, self._reinit, self._brake_next = (
                    np.tile(x0, (N + 1, 1)),
                    None,
                    0,
                    True,
                    False,
                )
                control = Control(delta=float(self._u_applied[0]), ax=c.ax_min)
                self._u_applied = np.array([control.delta, control.ax])
                return MPCResult(
                    control,
                    "solved",
                    time.perf_counter() - t0,
                    to_legacy(self._X).copy(),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                )
        rows_c = np.tile(_NO_ROW, (N, 2, 1))
        if corridor is not None:  # nodes 1..N, left then right
            rows_c = np.stack(
                [np.column_stack([corridor.n_left[1:], corridor.c_left[1:]]),
                 np.column_stack([corridor.n_right[1:], corridor.c_right[1:]])], axis=1,
            )  # fmt: skip
        cap = np.full(N, c.delta_max)
        if lock_steer:  # hold delta near zero, unwinding at the slew limit (as the LTV)
            cap = np.maximum(_LOCK_DELTA, abs(self._u_applied[0]) - c.ddelta_max * (np.arange(N) + 1))
        self._ctx, self.last_rows = (np.concatenate([H, rows_c], axis=1), v_cap, cap), H
        self._diag = None
        X, U, status = (self._ipopt if self._solver is None else self._acados)(x0, ref, mu)
        so = sc = sf = 0.0
        self._brake_next = False
        if status in _OK and np.isfinite(X).all() and np.isfinite(U).all():
            self._fails = 0
            self._X, self._U = X, U
            control, status, X1 = Control(delta=float(X[1, 6]), ax=float(X[1, 7])), _OK[status], X
            rows = self._slack["rows"]
            so, sc, sf = (
                float(rows[:, :J].max()),
                float(rows[:, J:].max()),
                float(self._slack["friction"].max()),
            )
            if yield_slots:
                self._brake_next = float(rows[:, yield_slots].max()) > c.yield_slack_brake
                if self._brake_next:
                    _log.info(
                        "yield row slack %.2f m: planned stop on the next tick",
                        float(rows[:, yield_slots].max()),
                    )
        else:
            self._fails += 1
            self._warm = None
            if self._fails <= 2 and self._X is not None:  # reuse the previous plan shifted one node
                X1 = np.vstack([self._X[1:], self._X[-1:]])
                if np.isfinite(x0).all():
                    X1[:, 2] += unwrap_near(X1[0, 2], x0[2]) - X1[0, 2]
                self._X, status = X1, "fallback_shift"
                control = Control(delta=float(X1[1, 6]), ax=float(X1[1, 7]))
            else:  # shortcut: brake with held steering; the full fallback chain is A9
                self._X, status = None, "fallback_brake"
                control, X1 = Control(delta=float(self._u_applied[0]), ax=c.ax_min), np.tile(x0, (N + 1, 1))
        self._u_applied = np.array([control.delta, control.ax])
        diag = self._diag if self.diagnostics and self._solver is not None else None
        return MPCResult(
            control, status, time.perf_counter() - t0, to_legacy(X1).copy(), sf, so, 0.0, sc, diag
        )
