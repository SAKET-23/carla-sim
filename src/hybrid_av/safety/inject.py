"""Test-only: a controller wrapper that runs the FallbackSelector and makes the primary fail on purpose."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import replace
from unittest import mock

import numpy as np

from hybrid_av.mpc.controller import MPCResult
from hybrid_av.safety.fallback import FallbackConfig, FallbackSelector
from hybrid_av.types import Control, LocalTrajectory

KINDS = ("exception", "nan", "infeasible", "overrun", "stale")


def traj_from_route(ego, route, v_ref: float, K: int = 41) -> LocalTrajectory:
    """What a live planner publishes: the route centre line ahead of the ego at constant speed, 0.1 s apart."""
    t = np.arange(K) * 0.1
    d = route.sample(route.project(ego.x, ego.y).s + v_ref * t)
    z = np.zeros(K)
    return LocalTrajectory(
        t=t, x=d["x"], y=d["y"], psi=d["psi"], v=z + v_ref, kappa=d["kappa"], a=z, status="ok", cost=0.0,
        t0=ego.t, d_left=z + 1.75, d_right=z - 1.75, specs=(),
    )  # fmt: skip


class Guarded:
    """`solve` has the controller's signature, so it can replace `AutonomyStack.mpc`.

    From tick `tick` on, `kind` is injected on every tick (the solver stays dead). `freeze_traj`: the trajectory feed
    stops at the fault too, so the last valid trajectory ages (F3-02); False keeps it fresh (F3-01 holds L2)."""

    def __init__(self, inner, params, route, cfg: FallbackConfig, kind=None, tick=0, freeze_traj=True):
        self.inner, self.route, self.cfg, self.params = inner, route, cfg, params
        self.kind, self.tick, self.freeze = kind, tick, freeze_traj
        self.reset()

    def reset(self) -> None:
        self.inner.reset()
        self.sel, self.k, self.traj, self.traj_t, self.levels = (
            FallbackSelector(self.params, self.cfg),
            0,
            None,
            0.0,
            [],
        )

    def solve(self, ego, ref, mu, **kw) -> MPCResult:
        active = self.kind is not None and self.k >= self.tick
        kind = self.kind if active else None
        self.k += 1
        if not (active and self.freeze) or self.traj is None:
            self.traj, self.traj_t = traj_from_route(ego, self.route, float(ref.v[0])), ego.t
        age = ego.t - self.traj_t
        if kind == "stale":
            age = max(age, 0.6)
        t0 = time.perf_counter()
        try:
            if kind == "exception":
                raise RuntimeError("injected solver exception")
            if kind == "overrun":
                time.sleep(0.08)
            with self._infeasible() if kind == "infeasible" else nullcontext():
                res = self.inner.solve(ego, ref, mu, **kw)
        except RuntimeError:
            res = None
        if kind == "nan":
            res = replace(res, control=Control(float("nan"), float("nan")))
        compute = time.perf_counter() - t0
        level, u = self.sel.step(
            result=res, compute_s=compute, traj_age_s=age, ego=ego, mu_hat=mu, traj=self.traj, route=self.route
        )  # fmt: skip
        self.levels.append(level)
        if level > 0:
            self.inner.notify_applied(u)
        n = len(ref.x)
        base = res or MPCResult(u, "fallback_brake", compute, np.zeros((n, 6)), 0.0, 0.0, 0.0)
        return replace(base, control=u, status="fallback_brake" if level >= 2 else base.status)

    def _infeasible(self):
        """Force the QP/NLP of whichever controller is wrapped to report failure."""
        if hasattr(self.inner, "_solve_qp"):
            return mock.patch.object(self.inner, "_solve_qp", lambda *a, **k: None)
        from hybrid_av.mpc import nmpc

        return mock.patch.object(
            nmpc, "solve_ipopt", lambda m, c, t, x0, ref, mu, warm=None: (
                np.zeros((c.N + 1, 8)), np.zeros((c.N, 2)), "Infeasible_Problem_Detected")
        )  # fmt: skip
