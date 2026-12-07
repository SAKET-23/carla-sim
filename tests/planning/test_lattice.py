import dataclasses
import importlib.util
import os
import pathlib
import statistics
import sys
import time

import numpy as np
import pytest

from hybrid_av.planning.frenet import cartesian_to_frenet, frenet_to_cartesian, frenet_to_cartesian_arrays
from hybrid_av.planning.lattice import REASONS, FrenetPlanner, LatticeConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import (
    Costmap,
    EgoState,
    Hypothesis,
    LanePlan,
    Maneuver,
    ObjectClass,
    OddStatus,
    PredictedObject,
    TrafficContext,
    TrafficLightState,
)
from hybrid_av.vehicle.params import VehicleParams

ROUTE = RouteBuilder.straight(400.0, 15.0)
PARAMS = VehicleParams()
CTX = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 15.0, 3.5, 0.0, 1.0)
T31 = np.arange(31) * 0.1


def obj(tid, x0, y0, vx=0.0, vy=0.0, prob=1.0, size=(4.5, 1.9, 1.5)):
    psi = np.arctan2(vy, vx) if vx or vy else 0.0
    h = Hypothesis(prob, x0 + vx * T31, y0 + vy * T31, np.full(31, psi), np.zeros(31))
    return PredictedObject(tid, ObjectClass.CAR, size, (h,))


def world(x=20.0, y=0.0, v=10.0, preds=(), mu=1.0, costmap=None, route=ROUTE, psi=0.0, ax=0.0):
    plan = LanePlan((1,), route, ("follow",), (route.x[-1], route.y[-1]), ())
    ego = EgoState(0.0, x, y, psi, v, 0.0, 0.0, ax)
    return WorldModel(ego, plan, 1, (), tuple(preds), costmap, CTX, mu, OddStatus(True, (), mu, 0.0))


def man(v=10.0, s_stop=None, leave=False):
    return Maneuver("LANE_FOLLOW", 1, v, s_stop, allow_leave_lane=leave)


def planner(**kw):
    return FrenetPlanner(PARAMS, LatticeConfig(**kw))


def reasons(p):
    return [REASONS[r] for r in p.last.reason]


def test_vectorised_conversion_matches_scalar():
    r = RouteBuilder.concat(RouteBuilder.arc(60.0, 0.9, 10.0), RouteBuilder.arc(60.0, -0.9, 10.0))
    rng = np.random.default_rng(0)
    a = rng.uniform(5, r.length - 5, 20), rng.uniform(1, 15, 20), rng.uniform(-2, 2, 20)
    b = rng.uniform(-2, 2, 20), rng.uniform(-1, 1, 20), rng.uniform(-1, 1, 20)
    out = frenet_to_cartesian_arrays(r, *a, *b)
    for i in range(20):
        ref = frenet_to_cartesian(
            r, type(cartesian_to_frenet(r, 0, 0, 0, 1, 0, 0))(*(x[i] for x in (*a, *b)))
        )
        got = [out[k][i] for k in ("x", "y", "psi", "v", "kappa", "a")]
        assert np.allclose(got, ref, atol=1e-9)


def test_reject_curvature():
    r = RouteBuilder.arc(60.0, 1.5, 10.0)  # kappa = 0.0167
    ego = r.sample(np.array([5.0]))
    w = world(ego["x"][0], ego["y"][0], 8.0, route=r, psi=ego["psi"][0])
    assert planner().plan(w, man(8.0), 0.0).status == "ok"
    p = planner(kappa_max=0.01)
    assert p.plan(w, man(8.0), 0.0).status == "stop"
    assert set(reasons(p)) == {"curvature"}


def test_reject_accel_bounds():
    p = planner(a_max=0.1, a_brake_max=1.0)
    traj = p.plan(world(v=10.0), man(10.0), 0.0)
    assert "accel" in reasons(p)
    assert traj.status == "ok" and traj.a[1:].max() <= 0.1 + 1e-6 and traj.a[1:].min() >= -1.0 - 1e-6


def test_reject_friction_circle_with_low_mu():
    cfg = {"d_offsets": (0.0,), "T_set": (2.0,), "v_fracs": (1.0,)}
    for mu, rej in ((1.0, False), (0.35, True)):  # lateral 5 m/s^2 to the next lane: legal at mu 1.0 only
        p = planner(**cfg)
        w = world(v=12.0, mu=mu)
        p.plan(w, man(12.0, leave=True), 0.0)
        i = p.last.keys.index((3.5, 2.0, ("speed", 1.0, 2.0)))
        assert (REASONS[p.last.reason[i]] in ("friction", "accel")) == rej
    # braking cap at 0.35: 0.85 * 0.35 * 9.81 = 2.92
    p = planner()
    legal = p.plan(world(v=10.0, mu=1.0), man(0.0), 0.0)
    assert legal.a.min() < -2.95  # needs more than the 0.35 cap
    capped = p.plan(world(v=10.0, mu=0.35), man(0.0), 0.0)
    assert capped.a[1:].min() >= -2.93


def _costmap(x0, x1, y0, y1):
    cost = np.zeros((60, 400), np.uint8)
    cost[int((y0 + 15) / 0.5) : int((y1 + 15) / 0.5), int(x0 / 0.5) : int(x1 / 0.5)] = 254
    return Costmap(
        cost, np.zeros_like(cost, bool), np.zeros((1, 1)), np.zeros((1, 1)), 0.5, (0.0, -15.0), 0.0
    )


def test_reject_lethal_costmap_cell():
    p = planner()
    traj = p.plan(world(v=10.0, costmap=_costmap(50, 54, -1.5, 1.5)), man(10.0), 0.0)
    assert "costmap" in reasons(p)
    assert traj.status == "ok" and traj.x.max() < 50.0 - 2.35  # front bumper stays short of the lethal cells


def test_reject_overlap_with_predicted_box_same_time_step():
    p = planner()
    traj = p.plan(world(v=10.0, preds=[obj(7, 60.0, 0.0)]), man(10.0), 0.0)
    assert "overlap" in reasons(p)
    assert traj.x.max() + 2.35 <= 60.0 - 2.25 - 1.0 + 1e-6
    # the same footprint at a different time step is not an overlap: the object has left the lane before the ego arrives
    p2 = planner()
    p2.plan(
        world(v=10.0, preds=[obj(7, 40.0, 10.0, vy=-20.0)]), man(10.0), 0.0
    )  # crosses the lane at x = 40 by t = 0.7 s
    i = p2.last.keys.index((0.0, 2.0, ("speed", 1.0, 2.0)))
    assert reasons(p2)[i] == "ok"  # ego reaches x = 36 only at t = 1.6 s


def test_reject_outside_corridor():
    p = planner(d_offsets=(2.0, 3.0))
    assert p.plan(world(), man(), 0.0).status == "stop"
    assert "corridor" in reasons(p) and "ok" not in reasons(p)
    p = planner(d_offsets=(2.0, 3.0))
    assert p.plan(world(), man(leave=True), 0.0).status == "ok"


def test_no_candidate_returns_stop_status():
    p = planner()
    w = world(v=10.0, preds=[obj(7, 24.0, 0.0)])  # inflated footprint already touches the ego
    traj = p.plan(w, man(), 0.0)
    assert traj.status == "stop" and p.no_solution_count == 1
    assert np.all(np.diff(traj.v) <= 1e-9) and traj.v[-1] < 1e-6 and traj.a.min() >= -3.0 - 1e-6
    assert len(traj.t) == 41 and traj.d_left.shape == (41,)


def test_hysteresis_keeps_previous_choice_within_10pct():
    cfg = {"d_offsets": (0.5, -0.5), "v_fracs": (1.0,), "T_set": (3.0,)}
    p = planner(**cfg)
    p.plan(world(y=0.0), man(), 0.0)
    first = p.last.keys[p.last.chosen]
    p.plan(world(y=-0.02), man(), 0.1)  # right is now marginally cheaper
    assert p.last.keys[p.last.chosen] == first
    cost = p.last.cost
    assert np.sort(cost[np.isfinite(cost)])[0] > 0.9 * np.sort(cost[np.isfinite(cost)])[1]
    q = planner(hysteresis=0.0, **cfg)
    q.plan(world(y=0.0), man(), 0.0)
    q.plan(world(y=-0.02), man(), 0.1)
    assert q.last.keys[q.last.chosen][0] == -0.5 and first[0] == 0.5


def test_hysteresis_bonus_goes_to_previous_decision_not_only_previous_key():
    cfg = {"d_offsets": (0.5, -0.5), "v_fracs": (1.0,), "T_set": (3.0,)}
    p = planner(**cfg)
    info = {"t_a": 9.0, "t_exit": 0.0, "s_a": 1e9}
    p._decide = lambda w, t, cart, d, s_end, c, lw: ([], {(1, 0): ("go" if d[c, -1] > 0 else "yield", info)})
    p.plan(world(y=0.0), man(), 0.0)
    assert p._prev_dec == {(1, 0): "go"}  # tick 1: symmetric costs, the stable sort picks d = +0.5
    for y, expect in ((-0.02, 0.5), (-0.4, -0.5)):  # small swap keeps the decision; a gap > 10 % flips it
        p._prev_dec, p._prev_key = {(1, 0): "go"}, None  # decision memory only
        p.plan(world(y=y), man(), 0.1)
        assert p.last.keys[p.last.chosen][0] == expect, y
        c = np.sort(p.last.cost[np.isfinite(p.last.cost)])
        assert (c[0] > 0.9 * c[1]) == (expect == 0.5)


def test_hysteresis_is_per_object_a_new_object_does_not_remove_it():
    cfg = {"d_offsets": (0.5, -0.5), "v_fracs": (1.0,), "T_set": (3.0,)}
    p = planner(**cfg)
    info = {"t_a": 9.0, "t_exit": 0.0, "s_a": 1e9}
    one = lambda w, t, cart, d, s_end, c, lw: ([], {(1, 0): ("go" if d[c, -1] > 0 else "yield", info)})
    p._decide = one
    p.plan(world(y=0.0), man(), 0.0)
    assert p._prev_dec == {(1, 0): "go"}
    p._decide = lambda w, t, cart, d, s_end, c, lw: (  # tick 2: a new object (2, 0) appears
        [],
        {**one(w, t, cart, d, s_end, c, lw)[1], (2, 0): ("go", info)},
    )
    p._prev_key = None  # decision memory only
    p.plan(world(y=-0.02), man(), 0.1)
    assert p.last.keys[p.last.chosen][0] == 0.5  # first object's decision still held within the 10 % band


def test_stop_at_s_stop_ends_within_0p2m_of_point():
    p = planner()
    traj = p.plan(world(x=20.0, v=6.0), man(10.0, s_stop=32.0), 0.0)
    assert traj.status == "ok" and abs(traj.x[-1] - 32.0) < 0.2 and traj.v[-1] < 0.1


def test_follow_settles_at_headway_1p8s_behind_constant_speed_lead():
    p, x, v, a, lx, vl = planner(), 20.0, 8.0, 0.0, 70.0, 8.0
    for k in range(300):
        traj = p.plan(world(x=x, v=v, ax=a, preds=[obj(5, lx, 0.0, vx=vl)]), man(12.0), 0.1 * k)
        assert traj.status == "ok"
        x, v, a = traj.x[1], traj.v[1], traj.a[1]
        lx += vl * 0.1
    gap = (lx - 4.5 / 2) - (x + PARAMS.length / 2)  # bumper to bumper
    assert abs(gap - (5.0 + 1.8 * vl)) < 1.0 and abs(v - vl) < 0.3, (gap, v)


def _crossing(x0=45.0, y0=-12.5, vy=5.0):
    return obj(3, x0, y0, vy=vy)


def test_crossing_object_yield_when_ego_cannot_clear_first():
    p = planner()
    traj = p.plan(world(x=20.0, v=10.0, preds=[_crossing()]), man(10.0), 0.0)
    assert traj.status == "ok"
    (spec,) = [s for s in traj.specs if s.track_id == 3]
    assert spec.kind == "yield" and abs(spec.s_a - (45 - 1.95 - 2.35 - 20.0)) < 0.5
    assert traj.v[-1] < 10.0  # braking, not accelerating through


def test_crossing_object_go_when_ego_clears_first_and_no_spec_emitted():
    p = planner()
    traj = p.plan(world(x=20.0, v=10.0, preds=[_crossing(32.0, -18.0)]), man(10.0), 0.0)
    assert traj.status == "ok" and traj.specs == ()
    assert p._prev_dec == {(3, 0): "go"}
    assert traj.v[-1] > 9.5 and np.abs(traj.y).max() < 0.1


def test_stopped_object_in_lane_no_free_lane_gives_yield_spec():
    p = planner()
    traj = p.plan(world(x=20.0, v=8.0, preds=[obj(4, 60.0, 0.0)]), man(8.0), 0.0)
    assert [(s.track_id, s.kind) for s in traj.specs] == [(4, "yield")]
    assert np.abs(traj.y).max() < 0.1 and traj.x.max() < 60.0 - 2.25 - 2.35


def test_stopped_object_free_lane_gives_keep_left_spec():
    p = planner()
    traj = p.plan(world(x=20.0, v=8.0, preds=[obj(4, 45.0, 0.0)]), man(8.0, leave=True), 0.0)
    assert [(s.track_id, s.kind) for s in traj.specs] == [(4, "keep_left")]
    assert traj.y.max() > 2.5
    k = np.argmin(
        np.abs(traj.x - 45.0)
    )  # lateral clearance between the boxes, centre offset minus half widths
    assert traj.y[k] - 0.95 - 0.95 >= 1.0


def test_go_to_yield_switch_allowed_only_while_comfortable_stop_exists():
    p = planner()
    p.plan(world(x=20.0, v=10.0, preds=[_crossing(32.0, -18.0)]), man(10.0), 0.0)
    assert p._prev_dec == {(3, 0): "go"}
    traj = p.plan(
        world(x=5.0, v=10.0, preds=[_crossing(32.0, -10.0)]), man(10.0), 0.1
    )  # stop at 3 m/s^2 exists
    assert [s.kind for s in traj.specs] == ["yield"]
    # rule itself: stop distance v^2/(2*3) = 16.7 m
    p._prev_dec = {(3, 0): "go"}
    assert not p._allowed(([], {(3, 0): ("yield", {"s_a": 12.0})}), 10.0, 1.0)
    assert p._allowed(([], {(3, 0): ("yield", {"s_a": 18.0})}), 10.0, 1.0)
    y = ([], {(3, 0): ("yield", {"s_a": 10.8})})  # v = 8: stop distance 10.67 m at mu 1.0, 10.96 m at 0.35
    assert p._allowed(y, 8.0, 1.0) and not p._allowed(y, 8.0, 0.35)


def test_yield_to_go_needs_1s_margin():
    p = planner()
    p._prev_dec = {(3, 0): "yield"}
    assert not p._allowed(([], {(3, 0): ("go", {"t_a": 3.0, "t_exit": 2.5})}), 10.0, 1.0)
    assert not p._allowed(([], {(3, 0): ("go", {"t_a": 3.0, "t_exit": np.inf})}), 10.0, 1.0)
    assert p._allowed(([], {(3, 0): ("go", {"t_a": 3.0, "t_exit": 1.9})}), 10.0, 1.0)
    # integrated: after a yield, a go with 1.2 s of margin is taken
    p = planner()
    assert p.plan(world(x=20.0, v=10.0, preds=[_crossing()]), man(10.0), 0.0).specs[0].kind == "yield"
    traj = p.plan(world(x=20.0, v=10.0, preds=[_crossing(32.0, -18.0)]), man(10.0), 0.1)
    assert traj.specs == () and p._prev_dec == {(3, 0): "go"}


def test_hypothesis_below_0p15_ignored():
    w = lambda prob: world(x=20.0, v=8.0, preds=[obj(4, 45.0, 0.0, prob=prob)])
    low = planner().plan(w(0.1), man(8.0), 0.0)
    assert low.specs == () and low.v[-1] > 7.9
    assert [s.kind for s in planner().plan(w(0.2), man(8.0), 0.0).specs] == ["yield"]


def _bench_world(n_obj):
    preds = [obj(i, 60.0 + 12.0 * i, 3.5 * (-1) ** i, vx=2.0) for i in range(n_obj)]
    return world(x=20.0, v=10.0, preds=preds)


@pytest.mark.slow
def test_300_candidates_under_10ms():
    p = planner()
    w = _bench_world(4)
    p.plan(w, man(10.0, leave=True), 0.0)
    n = p.last.x.shape[0]
    p.reset()
    ts = []
    for _ in range(30):
        t = time.perf_counter()
        p.plan(w, man(10.0, leave=True), 0.0)
        ts.append((time.perf_counter() - t) * 1e3)
    med = statistics.median(ts)
    print(f"{n} candidates, 4 objects: median {med:.2f} ms")
    assert n >= 300 and med < 10.0, (n, med)


_PR_FILE = "PathPlanning/FrenetOptimalTrajectory/frenet_optimal_trajectory.py"


def test_matches_pythonrobotics_on_shared_scenario(monkeypatch):
    """P3-E2: needs a PythonRobotics checkout; point the PYTHONROBOTICS env var at it (never downloaded here)."""
    root = os.environ.get("PYTHONROBOTICS", "")
    path = pathlib.Path(root) / _PR_FILE
    if not root or not path.is_file():
        pytest.skip(f"set env var PYTHONROBOTICS to a PythonRobotics checkout containing {_PR_FILE}")
    monkeypatch.setattr(sys, "path", list(sys.path))  # the PR file prepends to sys.path; restored at teardown
    spec = importlib.util.spec_from_file_location("pr_frenet_optimal_trajectory", path)
    pr = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(pr)  # the file puts PathPlanning/ on sys.path for its sibling imports
    except ImportError as e:
        pytest.skip(f"PythonRobotics file needs a missing dependency: {e}")
    T, dt, v0, vt, d0 = 3.0, 0.1, 8.0, 10.0, 0.3
    ds_, vs = (-1.0, -0.5, 0.0, 0.5), (0.8, 1.0)  # shared sets: d_end in {-1..0.5}, v_end in {8, 10}
    w_jerk, w_time, w_dv = 0.05, 0.1, 0.3
    for name, val in {  # one shared horizon T; PR's arange(MIN_T, MAX_T, DT) then yields exactly [T]
        "DT": dt, "MIN_T": T, "MAX_T": T + dt / 2, "MAX_ROAD_WIDTH": 1.0, "D_ROAD_W": 0.5, "TARGET_SPEED": vt, "D_T_S": 2.0,
        "N_S_SAMPLE": 1, "MAX_SPEED": 100.0, "MAX_ACCEL": 2.5, "MAX_CURVATURE": 0.2, "ROBOT_RADIUS": 2.0,
        "K_J": w_jerk * dt,  # ours: w_jerk * sum(jerk^2) * dt; PR: K_J * sum(jerk^2)
        "K_T": w_time / 2, "K_D": w_dv, "K_LAT": 1.0, "K_LON": 1.0, "show_animation": False,
    }.items():  # fmt: skip
        monkeypatch.setattr(pr, name, val)
    # point obstacles clear of the winning path (both planners must agree on the best, not on every rejection)
    obstacles = [(45.0, -2.6), (55.0, 2.6)]
    wx = [0.0, 100.0, 200.0, 300.0, 400.0]
    *_, csp = pr.generate_target_course(wx, [0.0] * 5)
    fp = pr.frenet_optimal_planning(csp, 20.0, v0, 0.0, d0, 0.0, 0.0, np.array(obstacles))
    fp = fp[0] if isinstance(fp, list) else fp  # newer PythonRobotics returns [best_path, rejection_dict]
    assert fp is not None, "PythonRobotics found no path"
    cfg = {"d_offsets": ds_, "T_set": (T,), "v_fracs": vs, "w_jerk": w_jerk, "w_time": w_time}
    p = planner(**cfg, w_d=w_dv, w_v=w_dv, w_obj=0.0, w_gap=0.0)
    preds = [obj(i, x, y, size=(0.1, 0.1, 1.5)) for i, (x, y) in enumerate(obstacles)]
    traj = p.plan(world(x=20.0, y=d0, v=v0, preds=preds), man(vt), 0.0)
    assert traj.status == "ok"
    n = min(len(fp.y), len(traj.y))  # PR's time grid is 0..T-dt, ours 0..horizon
    dev = np.hypot(np.asarray(fp.x[:n]) - traj.x[:n], np.asarray(fp.y[:n]) - traj.y[:n]).max()
    print(f"max deviation vs PythonRobotics: {dev * 100:.4f} cm")
    assert dev < 0.05


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        LatticeConfig().dt = 0.2


def test_reject_lethal_cell_at_box_side_midpoint():
    """A cone beside the middle of the car is inside the 4.7 x 1.9 m box: neither the CG nor the corners see it."""
    p = planner()
    p.plan(world(v=0.0, costmap=_costmap(20.0, 20.5, 0.5, 1.0)), man(0.0), 0.0)  # contains (20.0, 0.95)
    still = np.flatnonzero(
        p.last.x.max(1) < 20.1
    )  # candidates that stay put: only the box side touches the cell
    assert (p.last.reason[still] == 0).sum() == 0 and "costmap" in reasons(p)
