import dataclasses
import logging
from functools import cache

import numpy as np
import pytest

pytest.importorskip("casadi")

from hybrid_av.config import load_dataclass
from hybrid_av.eval.runner import run_episode
from hybrid_av.geometry import obb_overlap
from hybrid_av.mpc import nmpc
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ConstraintSpec, Corridor, EgoState, ObjectClass
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.dynamics import rk4_step
from hybrid_av.vehicle.params import TyreParams, VehicleParams
from tests.mpc.helpers import circle_reference, straight_reference
from tests.mpc.swerve_cases import CAR, crossing_car, decel_reference, stopped_car

try:
    import acados_template  # noqa: F401

    HAVE_ACADOS = True
except ImportError:
    HAVE_ACADOS = False

BACKENDS = [
    pytest.param("acados", marks=pytest.mark.skipif(not HAVE_ACADOS, reason="acados_template missing")),
    "ipopt",
]
P, T = VehicleParams(), TyreParams()
CFG = load_dataclass(NMPCConfig, "configs/mpc/nmpc.yaml")
KMH = 1 / 3.6
# The expert's IDM standoff is s0 = 2 m (rl/expert.py): with the LTV rows the car stops 1.9-2.1 m behind the obstacle, so the
# plan's 3 m cannot be reached by any row type; test_swerve_closed_loop.py uses the same 1.5 m bar for the same scenario.
MIN_GAP = 1.5


@pytest.fixture(scope="module", autouse=True)
def _drop_ipopt_solvers():
    yield
    nmpc._NLP_CACHE.clear()  # test_nmpc_ipopt reads the iteration count of every cached solver


@cache
def _nmpc(backend: str) -> BicycleNMPC:
    return BicycleNMPC(P, T, CFG, backend=backend)


def _fresh(backend: str) -> BicycleNMPC:
    m = _nmpc(backend)
    m.reset()
    return m


def _loop(m, ref_fn, obs_fn, x0, steps, mu=1.0, dt=0.05):
    """Unit plant (RK4, one-step command delay) around m.solve with per-tick obstacles; x0 = [vx, vy, r, X, Y, psi]."""
    x, u_apply, xs, results = np.asarray(x0, float), np.zeros(2), [np.asarray(x0, float)], []
    for k in range(steps):
        ego = EgoState(k * dt, x[3], x[4], x[5], x[0], x[1], x[2])
        res = m.solve(ego, ref_fn(ego), mu=mu, obstacles=obs_fn(k * dt))
        x = rk4_step(x, u_apply, P, dt)
        xs.append(x)
        u_apply = np.array([res.control.delta, res.control.ax])
        results.append(res)
    return np.array(xs), results


@pytest.mark.parametrize("backend", BACKENDS)
def test_crossing_car_no_swerve_nmpc(backend):
    grid = (
        [(t, x) for t in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0) for x in (3.0, 4.0, 5.0)]
        if backend == "acados"
        else [(0.8, 4.0), (1.5, 4.0)]
    )
    for t_cross, x_path in grid:
        obs_fn = crossing_car(t_cross, x_path)
        xs, results = _loop(
            _fresh(backend), lambda e: decel_reference(e, N=CFG.N), obs_fn, [6.0, 0, 0, -9.0, 0, 0], 60
        )
        assert np.abs(xs[:, 4]).max() < 0.2, (t_cross, x_path)
        assert all(r.status in ("solved", "solved_inaccurate") for r in results), (t_cross, x_path)
        for k, x in enumerate(xs):
            car = obs_fn(k * CFG.dt)[0]
            assert not obb_overlap(
                (x[3], x[4], x[5], P.length, P.width), (car.x, car.y, car.yaw, car.length, car.width)
            ), (t_cross, x_path, k)


def _episode(backend, sc):
    lm, sim = LongitudinalMap(), LiteSim(P, LongitudinalMap())
    stack = AutonomyStack(P, lm, MPCConfig(N=CFG.N, obstacle_rows="spec"), ReferenceConfig())
    stack.mpc = _nmpc(backend)  # the stack's reference generator only reads N and dt from the MPCConfig
    try:
        return run_episode(sim, sc, stack, ExpertPolicy())
    finally:
        sim.close()


_STOPPED = [(70, 0.35), (30, 1.0)]
_STOPPED_ALL = [(v, mu) for v in (30, 50, 70) for mu in (1.0, 0.35)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_stopped_car_in_lane_stops_nmpc(backend):
    for v_kmh, mu in _STOPPED_ALL if backend == "acados" else _STOPPED:
        sc = stopped_car(v_kmh * KMH, mu, 0)
        tr = _episode(backend, sc).trace
        gap = sc.actors[0].params["s"] - CAR[0] / 2 - (tr["x"][-1] + P.a + 0.5)
        assert np.abs(tr["y"]).max() < 0.2 and gap >= MIN_GAP, (v_kmh, mu, np.abs(tr["y"]).max(), gap)


def _cutin_scenario(ttc=1.5, v_e=10.0, v_l=4.0, t_cut=1.0, t_lc=2.0):
    """The cut_in actor from the left lane; the gap is `ttc` s of closing time when the lane change starts."""
    gap = ttc * (v_e - v_l)  # bumper to bumper if the ego holds v_e until t_cut (cut_in.build's convention)
    s0 = (4.7 + CAR[0]) / 2 + gap + v_e * t_cut - v_l * t_cut
    cutter = ScriptedActor(
        1, ObjectClass.CAR, "cut_in", {"s0": s0, "v": v_l, "lane": 1.0, "t_cut": t_cut, "t_lc": t_lc}
    )
    return Scenario(
        "cut_in",
        0,
        RouteBuilder.straight(300.0, v_e, 3.5),
        None,
        (),
        1.0,
        (cutter,),
        (),
        (),
        10.0,
        v_e,
        0.0,
        (1, 0),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_cutin_ttc_1p5_no_collision(backend):
    res = _episode(backend, _cutin_scenario())
    tr = res.trace
    gap = np.hypot(tr["actors_xy"][:, 0, 0] - tr["x"], tr["actors_xy"][:, 0, 1] - tr["y"])
    print(f"cut-in {backend}: min centre distance {np.nanmin(gap):.2f} m, infractions {res.infractions}")
    assert sum(v for k, v in res.infractions.items() if k.startswith("collision")) == 0, res.infractions


def _corridor(n, left, right):
    """y <= left and y >= right on every node (row 0 neutral)."""
    nl, nr = np.tile([0.0, 1.0], (n + 1, 1)), np.tile([0.0, -1.0], (n + 1, 1))
    cl, cr = np.full(n + 1, left), np.full(n + 1, -right)
    for a, c in ((nl, cl), (nr, cr)):
        a[0], c[0] = 0.0, 1.0
    return Corridor(nl, cl, nr, cr)


@pytest.mark.parametrize("backend", BACKENDS)
def test_infeasible_corridor_slack_not_crash(backend):
    m, ego = _fresh(backend), EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0)
    corridor = _corridor(CFG.N, left=0.2, right=0.5)  # the left bound is 0.3 m below the right one
    for k in range(5):
        res = m.solve(
            dataclasses.replace(ego, t=k * CFG.dt),
            straight_reference(ego, 8.0, CFG.N),
            1.0,
            corridor=corridor,
        )
        assert res.status in ("solved", "solved_inaccurate"), res.status
        assert res.slack_corridor_max > 0.05 and np.isfinite(res.control.delta)


@pytest.mark.parametrize("backend", BACKENDS)
def test_corridor_binds_when_feasible(backend):
    m, ego = _fresh(backend), EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0)
    ref = straight_reference(ego, 8.0, CFG.N)
    ref = dataclasses.replace(ref, y=ref.y + 1.0)  # the reference sits 1 m left, the corridor ends at 0.3 m
    res = m.solve(ego, ref, 1.0, corridor=_corridor(CFG.N, left=0.3, right=-5.0))
    assert res.predicted[-1, 4] < 0.45 and res.slack_corridor_max < 0.2


@pytest.mark.parametrize("backend", BACKENDS)
def test_friction_ellipse_slack_positive_when_forced(backend):
    ego = EgoState(
        0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.35
    )  # a_y = 4.9 m/s^2 against 0.85 * 0.35 * g = 2.9, no time to react
    res = _fresh(backend).solve(ego, circle_reference(ego, 40.0, 14.0, CFG.N), mu=0.35)
    assert res.slack_friction_max > 0.0 and np.isfinite([res.control.delta, res.control.ax]).all()
    assert res.status in ("solved", "solved_inaccurate")


@pytest.mark.parametrize("backend", BACKENDS)
def test_friction_ellipse_tyre_mode_slack_positive_when_forced(backend):
    cfg = dataclasses.replace(CFG, ay_mode="tyre")
    m = BicycleNMPC(P, T, cfg, backend=backend)
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.35)
    res = m.solve(ego, circle_reference(ego, 40.0, 14.0, cfg.N), mu=0.35)
    assert res.slack_friction_max > 0.0 and np.isfinite([res.control.delta, res.control.ax]).all()
    assert res.status in ("solved", "solved_inaccurate")


@pytest.mark.parametrize("backend", BACKENDS)
def test_yield_row_zero_lateral_coefficient_nmpc(backend):
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)
    ref = straight_reference(ego, 6.0, CFG.N)
    specs = [ConstraintSpec(1, 0, "yield", 9.0, 0.0, 1.0), ConstraintSpec(2, 0, "yield", 20.0, 0.5, 1.2)]
    m = _fresh(backend)
    m.solve(ego, ref, 1.0, specs=specs)
    ltv = BicycleMPC(P, MPCConfig(N=CFG.N, obstacle_rows="spec", max_obstacles=CFG.J))
    rows = []
    orig = ltv.qp.build
    ltv.qp.build = lambda *a, **k: (rows.append(np.array(a[7])), orig(*a, **k))[1]
    ltv.solve(ego, ref, 1.0, specs=specs)
    assert np.array_equal(m.last_rows, rows[0])
    used = m.last_rows[..., :2].any(-1)
    assert used.any() and np.all(m.last_rows[used][:, 1] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_slot_overflow_logged_not_raised(backend, caplog):
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)
    specs = [ConstraintSpec(i, 0, "yield", 30.0 + i, 0.0, 1.0) for i in range(10)]
    with caplog.at_level(logging.INFO, logger="hybrid_av.mpc.constraints"):
        res = _fresh(backend).solve(ego, straight_reference(ego, 6.0, CFG.N), 1.0, specs=specs)
    assert "dropped 2 of 10" in caplog.text and np.isfinite(res.control.ax)


@pytest.mark.parametrize("backend", BACKENDS)
def test_legacy_call_without_specs_runs(backend):
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    m = _fresh(backend)
    for k in range(5):
        res = m.solve(dataclasses.replace(ego, t=k * CFG.dt), straight_reference(ego, 10.0, CFG.N), 1.0)
        assert res.status == "solved" and max(res.slack_obstacle_max, res.slack_corridor_max) < 1e-9
