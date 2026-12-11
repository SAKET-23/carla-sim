import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import osqp

from hybrid_av.geometry import unwrap_near
from hybrid_av.mpc import native
from hybrid_av.mpc.constraints import (
    friction_rows,
    obstacle_halfplanes,
    select_specs,
    spec_rows,
    specs_from_reference,
)
from hybrid_av.mpc.linearize import linearize_horizon
from hybrid_av.mpc.qp import DIAG_FAMILIES, NX, QPBuilder
from hybrid_av.types import ConstraintSpec, Control, Corridor, EgoState, ObjectState, PredictedObject
from hybrid_av.vehicle.dynamics import rk4_step
from hybrid_av.vehicle.params import VehicleParams

_log = logging.getLogger(__name__)
_CREEP_PSI = 0.3  # rad, heading error above which creep_linearize acts (below it a stopped ego is left alone)
_V_LIN = 0.5  # m/s, floor of the linearisation speed with creep_linearize
_LOCK_DELTA = 0.01  # rad, steering bound while a yield row is in slack (spec mode)
_NO_LIMIT = 1e10  # OSQP rejects time_limit <= 0; this is its own default, i.e. disabled


def _yield_unavoidable(H, yield_slots, x0, a_dec, dt) -> bool:
    """True if some yield row is violated even under full braking from x0 (so its slack will be positive).
    Predicted before the solve, so steering is locked in that same tick; a QP re-solve does not converge reliably."""
    v = x0[0]
    tau = (np.arange(len(H)) + 1) * dt
    gone = np.where(
        tau < v / a_dec, v * tau - 0.5 * a_dec * tau**2, 0.5 * v * v / a_dec
    )  # progress under full braking
    for j in yield_slots:
        a, b, rhs = H[:, j, 0], H[:, j, 1], H[:, j, 2]
        used = (a != 0.0) | (b != 0.0)  # unused rows are [0, 0, 1]
        if np.any(used & (gone * np.hypot(a, b) > rhs - a * x0[3] - b * x0[4])):
            return True
    return False


@dataclass(frozen=True, slots=True)
class MPCConfig:
    N: int = 20  # horizon steps
    dt: float = 0.05  # s
    state_lpf_tau: float = (
        0.0  # s, first-order low-pass on the measured vy, r at the start of solve (0 = off; C3)
    )
    steer_tau: float = (
        0.0  # s, steering actuator lag the stack compensates (AutonomyStack, F4); the plan itself is lag-free
    )
    Q: tuple[float, ...] = (1.0, 0.5, 0.5, 0.0, 0.0, 0.0)  # weights on [vx, vy, r, X, Y, psi]
    w_lat: float = 20.0  # cross-track error weight
    w_lon: float = 2.0  # along-track error weight
    w_psi: float = 10.0  # heading error weight
    R: tuple[float, float] = (1.0, 0.5)  # [delta, ax]
    R_delta: tuple[float, float] = (50.0, 1.0)  # per-step change of [delta, ax]
    P_scale: float = 5.0  # terminal weight = P_scale * stage weight
    delta_max: float = 0.70  # rad
    ddelta_max: float = 0.15  # rad per step
    ax_min: float = -4.5
    creep_linearize: bool = False  # linearise at >= _V_LIN so steering has an effect from rest (else a heading error at v=0 deadlocks)
    ax_max: float = 2.5
    mu_default: float = 1.0
    friction_margin: float = 0.85  # use 85 % of mu*g
    w_slack_friction: float = 1e4
    w_slack_obstacle: float = 1e5
    max_obstacles: int = 4
    obstacle_margin: float = 1.0  # m added to half-widths
    max_iter: int = 4000
    eps_abs: float = 1e-4
    eps_rel: float = 1e-4
    time_limit: float = 0.0  # s, OSQP wall-clock limit; 0 = off (deterministic; max_iter bounds the work), see configs/mpc/realtime.yaml
    cold_start_time_factor: float = (
        4.0  # first solve after reset() gets this x time_limit (only if time_limit > 0)
    )
    obstacle_rows: Literal["legacy", "spec"] = (
        "legacy"  # spec: rows from the reference, not from the previous plan
    )
    w_slack_corridor: float = 1e4
    use_corridor: bool = False
    cbf_gamma: float = 0.0
    cbf_mode: Literal["keep", "replace"] = (
        "keep"  # replace: CBF rows instead of the plain object rows (needs cbf_gamma > 0)
    )
    terminal_stop: bool = False
    a_comfort: float = 3.0
    spec_prob_min: float = 0.15
    dual_warm_start: bool = False  # off: measured more OSQP iterations than primal-only (A9, C1-08 set)
    compiled_assembly: bool = True  # C linearize_horizon (mpc/native) when it builds, else the Python path
    yield_slack_brake: float = 0.3  # m of yield-row slack that requests a planned stop on the next tick


@dataclass(frozen=True, slots=True)
class Reference:
    """Horizon reference. All arrays have length N+1 (k = 0..N)."""

    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray  # unwrapped and continuous with ego heading
    v: np.ndarray
    kappa: np.ndarray  # curvature, 1/m
    s: np.ndarray  # route arc length, m


@dataclass(frozen=True, slots=True)
class MPCResult:
    """On `fallback_*` statuses, `cost`, `slack_friction_max` and `slack_obstacle_max` are 0.0 and not meaningful; read `status` first."""

    control: Control  # first move, after any fallback
    status: Literal["solved", "solved_inaccurate", "fallback_shift", "fallback_brake", "hold"]
    solve_time: float  # s, wall clock including assembly
    predicted: np.ndarray  # (N+1, 6)
    slack_friction_max: float
    slack_obstacle_max: float
    cost: float
    slack_corridor_max: float = 0.0  # 0.0 without corridor rows and on fallbacks
    diag: dict[str, float] | None = (
        None  # active-constraint counts and solver iterations; only with `diagnostics` on
    )


def _point_at(ref: Reference, s: float) -> np.ndarray:
    """World (x, y) at arc length s of the reference, extended straight before its start and past its end."""
    k = 0 if s <= ref.s[0] else -1
    if ref.s[0] < s < ref.s[-1]:
        return np.array([np.interp(s, ref.s, ref.x), np.interp(s, ref.s, ref.y)])
    return np.array([ref.x[k], ref.y[k]]) + (s - ref.s[k]) * np.array(
        [np.cos(ref.psi[k]), np.sin(ref.psi[k])]
    )


def _project(ref: Reference, p: np.ndarray) -> float:
    """Arc length of the reference point nearest to the world point p (tangent-extrapolated from that node)."""
    # shortcut: global nearest node, a looping reference can pick the wrong branch; upgrade if a loop route is used
    i = int(np.argmin(np.hypot(ref.x - p[0], ref.y - p[1])))
    return float(ref.s[i] + (p - [ref.x[i], ref.y[i]]) @ [np.cos(ref.psi[i]), np.sin(ref.psi[i])])


class BicycleMPC:
    def __init__(self, params: VehicleParams, cfg: MPCConfig) -> None:
        self.params, self.cfg = params, cfg
        self.diagnostics = (
            False  # on: MPCResult.diag holds the active rows per family and the OSQP iterations
        )
        self.qp = QPBuilder(params, cfg)
        self.reset()

    def reset(self) -> None:
        self._prob: osqp.OSQP | None = (
            None  # OSQP keeps duals/rho across solves; a new episode must start from a fresh setup
        )
        self._u_applied = np.zeros(2)
        self._lpf: tuple[float, float] | None = None  # filtered (vy, r), state_lpf_tau
        self._plan_x: np.ndarray | None = None  # previous (N+1, 6) prediction
        self._plan_u: np.ndarray | None = None  # previous (N, 2) inputs
        self._y: np.ndarray | None = None  # duals of the last solved QP; None after a fallback tick
        self._fails = 0
        self._cost = 0.0
        self._status = "solved"
        self._brake_next = False  # spec mode: yield-row backstop for the next tick
        self._yield_line: dict[
            tuple[int, int], np.ndarray
        ] = {}  # (track, hypothesis) -> world (x, y) of the stop line

    def notify_applied(self, control: Control) -> None:
        """A fallback level, not this controller, commanded `control`: continue (slew limit, R_delta) from it."""
        self._u_applied = np.array([control.delta, control.ax])
        if self._plan_u is not None:
            self._plan_u[0] = self._u_applied

    def _hold_yield_lines(self, specs: list[ConstraintSpec], ref: Reference) -> list[ConstraintSpec]:
        """Keep the stop point of a yield spec the ego is inside, in world coordinates (the s origin can shift on replan), never behind the ego."""
        held, out = {}, []
        for sp in specs:
            if sp.kind == "yield":
                key = (sp.track_id, sp.hypothesis)
                if sp.s_a <= ref.s[0] and key in self._yield_line:
                    held[key] = self._yield_line[key]
                    sp = replace(
                        sp, s_a=max(_project(ref, held[key]), float(ref.s[0]))
                    )  # never behind the ego
                else:
                    held[key] = _point_at(ref, sp.s_a)
            out.append(sp)
        self._yield_line = held  # a line dies with its spec
        return out

    def _nominal(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Previous plan shifted one step (last input repeated), or a zero-input rollout on the first call."""
        N, p, dt = self.cfg.N, self.params, self.cfg.dt
        if self._plan_x is None:
            u_bar = np.zeros((N, 2))
            x_bar = np.empty((N + 1, 6))
            x_bar[0] = x0
            for k in range(N):
                x_bar[k + 1] = rk4_step(x_bar[k], u_bar[k], p, dt)
            return x_bar, u_bar
        u_bar = np.vstack([self._plan_u[1:], self._plan_u[-1:]])
        x_bar = np.vstack([self._plan_x[1:], rk4_step(self._plan_x[-1], u_bar[-1], p, dt)])
        x_bar[:, 5] += unwrap_near(x_bar[0, 5], x0[5]) - x_bar[0, 5]
        x_bar[0] = x0
        return x_bar, u_bar

    def _solve_qp(self, Pm, q, Acon, l, u, z0, y0=None):
        """Returns the solution vector, or None unless OSQP reports solved / solved inaccurate."""
        c = self.cfg
        if self._prob is None:
            self._prob = osqp.OSQP()
            self._prob.setup(
                Pm, q, Acon, l, u, eps_abs=c.eps_abs, eps_rel=c.eps_rel, max_iter=c.max_iter,
                time_limit=c.time_limit or _NO_LIMIT, polishing=False, verbose=False, warm_starting=True,
            )  # fmt: skip
        else:
            self._prob.update(Px=Pm.data, q=q, Ax=Acon.data, l=l, u=u)
        if y0 is None:
            self._prob.warm_start(x=z0)
        else:
            self._prob.warm_start(x=z0, y=y0)
        cold = (
            c.time_limit > 0 and self._plan_x is None
        )  # no previous plan: the nominal guess is far from the solution
        if cold:
            self._prob.update_settings(time_limit=c.time_limit * c.cold_start_time_factor)
        res = self._prob.solve(raise_error=False)
        self._iter = int(res.info.iter)
        self.osqp_times = (res.info.update_time, res.info.solve_time)  # s, read by scripts/bench_mpc.py
        if cold:
            self._prob.update_settings(time_limit=c.time_limit)
        if res.info.status_val not in (1, 2) or not np.all(np.isfinite(res.x)):
            return None
        self._status = "solved" if res.info.status_val == 1 else "solved_inaccurate"
        self._cost = float(res.info.obj_val)
        self._y_new = np.array(res.y)
        return res.x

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
        """specs=None: route mode, decisions from specs_from_reference. specs=() (e.g. from stop_trajectory) is an
        explicit decision with no rows, not "no obstacles known". Both only apply with obstacle_rows == "spec"."""
        t0 = time.perf_counter()
        c, p, qp = self.cfg, self.params, self.qp
        N = c.N
        if c.state_lpf_tau > 0:
            from hybrid_av.mpc.nmpc import lowpass_vy_r  # nmpc imports this module

            ego, self._lpf = lowpass_vy_r(ego, self._lpf, c.state_lpf_tau, c.dt)
        mu = max(mu, 1e-3)  # a non-positive estimate would make the a_x bounds cross
        x0 = rk4_step(ego.as_mpc_vector(), self._u_applied, p, c.dt)  # one-step delay compensation
        shift = unwrap_near(ref.psi[0], x0[5]) - ref.psi[0]
        ref = Reference(ref.x, ref.y, ref.psi + shift, ref.v, ref.kappa, ref.s)
        x_bar, u_bar = self._nominal(x0)
        x_lin = x_bar
        if (
            c.creep_linearize and abs(x0[5] - ref.psi[0]) > _CREEP_PSI
        ):  # steering has no first-order effect at v = 0: linearise as if creeping so it can steer out
            x_lin = x_bar.copy()
            x_lin[:, 0] = np.maximum(x_lin[:, 0], _V_LIN)
        lin = native.linearize_horizon(x_lin, u_bar, p, c.dt) if c.compiled_assembly else None
        A, B, cc = lin if lin is not None else linearize_horizon(x_lin, u_bar, p, c.dt)
        fric = friction_rows(x_bar, mu, c)
        yield_slots: list[int] = []
        lock_steer = False
        if c.obstacle_rows == "spec":
            t_nodes = ego.t + (np.arange(N) + 1) * c.dt
            if specs is None:
                specs = specs_from_reference(ref, obstacles, t_nodes, c, p.length, p.width)
            specs = self._hold_yield_lines(list(specs), ref)
            # nodes 0..N of the reference at ego.t + (k + 1) dt; the same predictions and t_rel feed spec_rows and
            # select_specs so that yield_slots indexes the slots spec_rows filled
            from hybrid_av.mpc.corridor import resample_predictions

            pred = resample_predictions(predictions, ego.t, ego.t + (np.arange(N + 1) + 1) * c.dt)
            H = spec_rows(specs, ref, obstacles, t_nodes[0], t_nodes, p.length, p.width, c, pred)
            slotted = select_specs(
                specs, ref, pred, c.max_obstacles, c.spec_prob_min, obstacles, t_nodes - t_nodes[0], c.dt
            )
            yield_slots = [j for j, sp in enumerate(slotted) if sp.kind == "yield"]
            # the latch dies with its yield spec
            latched = self._brake_next and bool(yield_slots)
            lock_steer = latched or _yield_unavoidable(H, yield_slots, x0, min(-c.ax_min, fric[2][0]), c.dt)
            brake_request = brake_request or latched
        else:
            H = obstacle_halfplanes(x_bar, obstacles, p.length, p.width, c, c.dt)
        v_cap = np.inf
        if c.terminal_stop and yield_slots:  # control-1 4.3: can stop before the most restrictive yield row
            d_n = min(slotted[j].s_a for j in yield_slots) - ref.s[N]
            a_brk = min(-c.ax_min, fric[2][0])
            v_brk = x0[0] - a_brk * N * c.dt
            v_cap = max(np.sqrt(2 * c.a_comfort * max(d_n, 0.0)), v_brk)
            # the cap is a full-braking plan: steering would ease the brake in the plant (vy*r is linearised), so lock it
            lock_steer = lock_steer or v_cap == v_brk
        Pm, q, Acon, l, u = qp.build(
            A, B, cc, x0, ref, self._u_applied, fric, H, brake_request, corridor, v_cap
        )
        if lock_steer:
            # A violated yield row can only be eased by braking. Steering would still shave progress at second order
            # and, re-linearised each tick, grows from rounding noise to the stop; so hold delta near zero, unwinding
            # at the slew limit from where it is.
            r_u = NX + NX * N
            cap = np.maximum(_LOCK_DELTA, abs(self._u_applied[0]) - c.ddelta_max * (np.arange(N) + 1))
            l[r_u : r_u + 2 * N : 2], u[r_u : r_u + 2 * N : 2] = -cap, cap
        z0 = np.zeros(qp.n_var)
        z0[: qp.iu0] = x_bar.ravel()
        z0[qp.iu0 : qp.sf0] = u_bar.ravel()
        y0 = None if self._y is None or not c.dual_warm_start else qp.shift_dual(self._y)
        z = self._solve_qp(Pm, q, Acon, l, u, z0, y0)
        solve_time = time.perf_counter() - t0
        diag = None
        if self.diagnostics:
            diag = {"iter": self._iter, "hit_cap": int(self._iter >= c.max_iter)}
            diag.update(
                qp.active_rows(Acon, z, l, u, self._y_new)
                if z is not None
                else dict.fromkeys((f"{a}_{f}" for a in ("act", "dual") for f in DIAG_FAMILIES), 0)
            )
        if z is not None:
            self._fails = 0
            status = self._status
            self._plan_x = z[: qp.iu0].reshape(N + 1, 6)
            self._plan_u = z[qp.iu0 : qp.sf0].reshape(N, 2)
            self._y = self._y_new
            sf, so = z[qp.sf0 : qp.so0], z[qp.so0 : qp.sc0]
            sf_max, so_max, cost = float(sf.max()), float(so.max()), self._cost
            sc_max = float(z[qp.sc0 : qp.st0].max()) if c.use_corridor else 0.0
            self._brake_next = False  # the planned-stop latch needs a yield row in slack on this very tick
            if yield_slots:
                y_slack = float(so.reshape(N, -1)[:, yield_slots].max())
                self._brake_next = y_slack > c.yield_slack_brake
                if self._brake_next:
                    _log.info("yield row slack %.2f m: planned stop on the next tick", y_slack)
        else:
            self._fails += (
                1  # a failure before any plan exists goes straight to fallback_brake (nothing to shift)
            )
            sf_max = so_max = cost = sc_max = 0.0
            self._brake_next = False
            self._y = None
            if self._fails <= 2 and self._plan_x is not None:
                status = "fallback_shift"
                self._plan_x, self._plan_u = x_bar, u_bar
            else:
                status = "fallback_brake"
                u_hold = np.array([self._u_applied[0], c.ax_min])
                self._plan_u = np.tile(u_hold, (N, 1))
                self._plan_x = x_bar.copy()
                for k in range(N):
                    self._plan_x[k + 1] = rk4_step(self._plan_x[k], u_hold, p, c.dt)
        control = Control(delta=float(self._plan_u[0, 0]), ax=float(self._plan_u[0, 1]))
        self._u_applied = self._plan_u[0].copy()
        return MPCResult(control, status, solve_time, self._plan_x.copy(), sf_max, so_max, cost, sc_max, diag)
