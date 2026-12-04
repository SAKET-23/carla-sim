"""NMPC model: Pacejka dynamic bicycle written once as CasADi expressions."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hybrid_av.geometry import unwrap_near
from hybrid_av.mpc.controller import MPCResult, Reference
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


class BicycleNMPC:
    def __init__(
        self, params: VehicleParams, tyre: TyreParams, cfg: NMPCConfig, backend: str = "ipopt"
    ) -> None:
        if backend != "ipopt":
            raise ValueError(f"backend {backend!r} not available yet (acados comes in A6)")
        self.params, self.tyre, self.cfg = params, tyre, cfg
        self.model = build_model(params, tyre)
        self.reset()

    def reset(self) -> None:
        self._u_applied = np.zeros(2)  # [delta, ax] commanded last tick
        self._warm: np.ndarray | None = None

    def notify_applied(self, control: Control) -> None:
        """A fallback level commanded `control`: the next solve starts from it (the IPOPT warm start has no input to overwrite)."""
        self._u_applied = np.array([control.delta, control.ax])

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
        warm = self._warm
        if warm is not None:  # the previous plan's heading may sit a lap away from the wrapped ego heading
            warm = warm.copy()
            warm[2 : 8 * (N + 1) : 8] += unwrap_near(warm[2], x0[2]) - warm[2]
        X, U, status = solve_ipopt(self.model, c, self.tyre, x0, ref, mu, warm)
        if status in _OK and np.all(np.isfinite(X)) and np.all(np.isfinite(U)):
            self._warm = np.concatenate(
                [np.vstack([X[1:], X[-1:]]).ravel(), np.vstack([U[1:], U[-1:]]).ravel()]
            )
            control, status, X1 = Control(delta=float(X[1, 6]), ax=float(X[1, 7])), _OK[status], X
        else:  # shortcut: brake with held steering; the full fallback chain is A9
            self._warm = None
            control = Control(delta=float(self._u_applied[0]), ax=c.ax_min)
            status, X1 = "fallback_brake", np.tile(x0, (N + 1, 1))
        self._u_applied = np.array([control.delta, control.ax])
        return MPCResult(
            control, status, time.perf_counter() - t0, X1[:, [3, 4, 5, 0, 1, 2]].copy(), 0.0, 0.0, 0.0
        )
