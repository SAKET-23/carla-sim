"""Scenario builders and an obstacle-aware closed loop for the swerve tests (A2)."""

import numpy as np

from hybrid_av.mpc.controller import Reference
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.dynamics import rk4_step

DT = 0.05
CAR = (4.7, 1.9, 1.5)


def decel_reference(ego: EgoState, a: float = 2.0, stop_x: float = 0.0, N: int = 20) -> Reference:
    """Straight line y = 0 starting one step ahead; speed v = sqrt(2 a (stop_x - x)) (zero past the stop point)."""
    x = np.empty(N + 1)
    v = np.empty(N + 1)
    x[0] = ego.x + ego.vx * DT
    for k in range(N + 1):
        v[k] = np.sqrt(max(2 * a * (stop_x - x[k]), 0.0))
        if k < N:
            x[k + 1] = x[k] + v[k] * DT
    z = np.zeros(N + 1)
    return Reference(x=x, y=z, psi=z.copy(), v=v, kappa=z.copy(), s=x.copy())


def crossing_car(t_cross: float, x_path: float, speed: float = 8.0):
    """obs_fn: a 4.7 x 1.9 m car driving along +y on x = x_path, centre at y = 0 at t = t_cross."""

    def obs_fn(t: float) -> tuple[ObjectState, ...]:
        y = speed * (t - t_cross)
        return (ObjectState(1, ObjectClass.CAR, x_path, y, 0.0, np.pi / 2, *CAR, 0.0, speed),)

    return obs_fn


def closed_loop_obs(mpc, ref_fn, obs_fn, x0, steps, mu=1.0, dt=DT):
    """`tests.mpc.helpers.closed_loop` plus per-tick obstacles `obs_fn(t)`; also returns the MPCResults and rows H."""
    x = np.asarray(x0, dtype=np.float64)
    xs, us, results, rows = [x], [], [], []
    orig = mpc.qp.build

    def rec(*a, **k):
        rows.append(np.array(a[7]))
        return orig(*a, **k)

    mpc.qp.build = rec
    try:
        u_apply = np.zeros(2)
        for k in range(steps):
            ego = EgoState(k * dt, x[3], x[4], x[5], x[0], x[1], x[2])
            res = mpc.solve(ego, ref_fn(ego), mu=mu, obstacles=obs_fn(k * dt))
            us.append(u_apply)
            x = rk4_step(x, u_apply, mpc.params, dt)
            xs.append(x)
            u_apply = np.array([res.control.delta, res.control.ax])
            results.append(res)
    finally:
        mpc.qp.build = orig
    return {"x": np.array(xs), "u": np.array(us), "results": results, "H": rows}


def stopped_car(v_limit: float, mu: float, seed: int) -> Scenario:
    """Single-lane straight road, a parked car 40-50 m ahead (seeded), ego starting at 40-60 % of the limit."""
    rng = np.random.default_rng(seed)
    s = 40.0 + float(rng.uniform(0.0, 10.0))
    route = RouteBuilder.straight(300.0, v_limit, 3.5)
    car = ScriptedActor(
        1, ObjectClass.CAR, "parked", {"s": s, "lateral": 0.0, "length": CAR[0], "width": CAR[1]}
    )
    return Scenario(
        "stopped_car",
        seed,
        route,
        None,
        (),
        mu,
        (car,),
        (),
        (),
        120.0,
        float(rng.uniform(0.4, 0.6)) * v_limit,
        0.0,
    )
