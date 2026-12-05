"""NMPC model: Pacejka dynamic bicycle written once as CasADi expressions."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from hybrid_av.geometry import unwrap_near
from hybrid_av.mpc.controller import MPCResult, Reference
from hybrid_av.safety.fallback import FallbackConfig, _pursuit
from hybrid_av.types import ConstraintSpec, Control, Corridor, EgoState, ObjectState, PredictedObject
from hybrid_av.vehicle.dynamics import TAU_KIN, V_BLEND_LO, V_FLOOR_EPS, V_KIN_SWITCH, rk4_step
from hybrid_av.vehicle.params import TyreParams, VehicleParams, stiffness_to_B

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
    return CasadiModel(ca.Function("f_pacejka", [x, u, mu], [xd]))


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


_NLP_CACHE: dict = {}
_OK = {"Solve_Succeeded": "solved", "Solved_To_Acceptable_Level": "solved_inaccurate"}


def _dts(cfg: NMPCConfig) -> np.ndarray:
    if cfg.grid == "uniform":
        return np.full(cfg.N, cfg.dt)
    return np.array([cfg.dt] * 10 + [2 * cfg.dt] * (cfg.N - 10))


def _build_nlp(model: CasadiModel, cfg: NMPCConfig) -> dict:
    N, dts = cfg.N, _dts(cfg)
    X = ca.SX.sym("X", 8, N + 1)
    U = ca.SX.sym("U", 2, N)
    x0, mu, R = ca.SX.sym("x0", 8), ca.SX.sym("mu"), ca.SX.sym("ref", 5, N + 1)
    cost, gaps = 0, [X[:, 0] - x0]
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
    w = ca.vertcat(ca.vec(X), ca.vec(U))
    p = ca.vertcat(x0, mu, ca.vec(R))
    solver = ca.nlpsol(
        "nmpc", "ipopt", {"x": w, "f": cost, "g": ca.vertcat(*gaps), "p": p},
        {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.bound_relax_factor": 0.0},
    )  # fmt: skip
    nx = 8 * (N + 1)
    lbw, ubw = np.full(nx + 2 * N, -np.inf), np.full(nx + 2 * N, np.inf)
    lbw[6:nx:8], ubw[6:nx:8] = -cfg.delta_max, cfg.delta_max
    lbw[7:nx:8], ubw[7:nx:8] = cfg.ax_min, cfg.ax_max
    lbw[nx::2], ubw[nx::2] = -cfg.ddelta_max / cfg.dt, cfg.ddelta_max / cfg.dt
    lbw[nx + 1 :: 2], ubw[nx + 1 :: 2] = -cfg.jerk_max, cfg.jerk_max
    return {"solver": solver, "lbw": lbw, "ubw": ubw, "model": model}


def solve_ipopt(
    model: CasadiModel,
    cfg: NMPCConfig,
    tyre: TyreParams,  # the tyre is already inside `model`; kept for the contract
    x0: np.ndarray,
    ref: Reference,
    mu: float,
    warm: np.ndarray | None = None,  # flat primal guess [X.ravel(), U.ravel()], e.g. the previous solution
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
    p = np.concatenate([x0, [mu], np.vstack([ref.x, ref.y, ref.psi, ref.v, ref.kappa]).ravel(order="F")])
    lbw, ubw = nlp["lbw"].copy(), nlp["ubw"].copy()
    lbw[:8] = ubw[:8] = x0
    res = nlp["solver"](x0=warm, p=p, lbx=lbw, ubx=ubw, lbg=0, ubg=0)
    w = np.asarray(res["x"]).ravel()
    nx = 8 * (N + 1)
    status = nlp["solver"].stats()["return_status"]
    return w[:nx].reshape(N + 1, 8), w[nx:].reshape(N, 2), status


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
    x, u, xdot, p = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("xdot", 8), ca.SX.sym("p", 8)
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
    w = [cfg.w_lat, cfg.w_lon, cfg.w_psi, cfg.w_v, cfg.w_r, *cfg.R]
    ocp = AcadosOcp()
    ocp.model = m
    ocp.parameter_values = np.zeros(8)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W, ocp.cost.W_e = 2 * np.diag([*w, *cfg.R_delta]), 2 * np.diag(w)  # acados cost is 1/2 y'Wy
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(9), np.zeros(7)
    ocp.constraints.x0 = np.zeros(8)
    ocp.constraints.idxbx = ocp.constraints.idxbx_e = np.array([6, 7])
    ocp.constraints.lbx = ocp.constraints.lbx_e = np.array([-cfg.delta_max, cfg.ax_min])
    ocp.constraints.ubx = ocp.constraints.ubx_e = np.array([cfg.delta_max, cfg.ax_max])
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
    out = Path(__file__).resolve().parents[3] / "build/acados" / m.name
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
        self.params, self.tyre, self.cfg = params, tyre, cfg
        self.model = build_model(params, tyre)
        self._solver = make_acados_solver(cfg, tyre, params) if backend == "acados" else None
        self.osqp_times = (0.0, 0.0)  # (preparation, feedback) s of the last acados tick, read by bench_mpc
        self.reset()

    def reset(self) -> None:
        self._u_applied = np.zeros(2)  # [delta, ax] commanded last tick
        self._warm: np.ndarray | None = None  # IPOPT primal guess
        self._X: np.ndarray | None = None  # last (shifted on a fallback) plan, (N+1, 8)
        self._fails = 0
        self._reinit = True  # acados: the next tick runs the multi-iteration start

    def notify_applied(self, control: Control) -> None:
        """A fallback level commanded `control`: the next solve starts from it (the IPOPT warm start has no input to overwrite)."""
        self._u_applied = np.array([control.delta, control.ax])

    # --- acados ---------------------------------------------------------
    def _stage_params(self, ref: Reference, mu: float) -> np.ndarray:
        n = self.cfg.N + 1
        return np.column_stack(
            [ref.x, ref.y, ref.psi, ref.v, ref.kappa, np.full(n, mu), np.full(n, self.cfg.c_x), np.full(n, self.cfg.c_y)]
        )  # fmt: skip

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
            if st != 0:
                break
        s.options_set("globalization_fixed_step_length", 1.0)
        return self._read(), np.array([s.get(k, "u") for k in range(c.N)]), st

    def _read(self) -> np.ndarray:
        return np.array([self._solver.get(k, "x") for k in range(self.cfg.N + 1)])

    def _acados(self, x0: np.ndarray, ref: Reference, mu: float) -> tuple[np.ndarray, np.ndarray, str]:
        s, c, P = self._solver, self.cfg, self._stage_params(ref, mu)
        X = self._X
        if not np.isfinite(x0).all():  # keep NaN out of the solver memory
            return np.full((c.N + 1, 8), np.nan), np.zeros((c.N, 2)), "nan_state"
        jump = X is not None and (
            np.hypot(ref.x[0] - X[1, 0], ref.y[0] - X[1, 1]) > c.reinit_jump
            or abs(x0[2] - X[1, 2]) > c.reinit_jump
        )
        self.osqp_times = (0.0, 0.0)
        if X is None or self._reinit or jump:
            t = time.perf_counter()
            X, U, st = self._cold(x0, ref, mu)
            fb = time.perf_counter() - t
        else:
            t = time.perf_counter()
            s.set(0, "lbx", x0), s.set(0, "ubx", x0)
            s.options_set("rti_phase", 2)  # the preparation phase ran after the previous command
            st = s.solve()
            fb = time.perf_counter() - t
            X, U = self._read(), np.array([s.get(k, "u") for k in range(c.N)])
        ok = st == 0 and np.isfinite(X).all() and np.isfinite(U).all()
        self._reinit = not ok
        if (
            ok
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
        X, U, status = solve_ipopt(self.model, self.cfg, self.tyre, x0, ref, mu, warm)
        ok = status in _OK and np.all(np.isfinite(X)) and np.all(np.isfinite(U))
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
        specs: Sequence[ConstraintSpec] = (),
    ) -> MPCResult:
        t0 = time.perf_counter()
        c, N = self.cfg, self.cfg.N
        mu = max(mu, 1e-3)
        s = rk4_step(ego.as_mpc_vector(), self._u_applied, self.params, c.dt)  # one-step delay compensation
        x0 = np.concatenate([s[3:6], s[0:3], self._u_applied])  # [X, Y, psi, vx, vy, r, delta, ax]
        shift = unwrap_near(ref.psi[0], x0[2]) - ref.psi[0]
        ref = Reference(ref.x, ref.y, ref.psi + shift, ref.v, ref.kappa, ref.s)
        X, U, status = (self._ipopt if self._solver is None else self._acados)(x0, ref, mu)
        if status in _OK and np.isfinite(X).all() and np.isfinite(U).all():
            self._fails = 0
            self._X = X
            control, status, X1 = Control(delta=float(X[1, 6]), ax=float(X[1, 7])), _OK[status], X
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
        return MPCResult(control, status, time.perf_counter() - t0, to_legacy(X1).copy(), 0.0, 0.0, 0.0)
