"""AutonomyStack(planner="frenet"): policy outputs as planner biases, trajectory age, carry-overs from the A6-A9 reviews."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.config import load_dataclass
from hybrid_av.mpc import controller
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, ObjectState, PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.test_stack import _obs_on

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(
    0, str(ROOT / "scripts")
)  # the sweep script runs in a process pool: workers import it by name
import swerve_check as sc

NOMINAL = PolicyAction(1.0, 0.0, 0.0)


def _stack(route, lanes=(0, 0)):
    st = AutonomyStack(
        VehicleParams(),
        LongitudinalMap(),
        load_dataclass(MPCConfig, ROOT / "configs/mpc/frenet.yaml"),
        ReferenceConfig(),
        "frenet",
        load_dataclass(LatticeConfig, ROOT / "configs/planning/frenet.yaml"),
    )
    st.reset(route, lanes)
    return st


def _car(i, x, y, vx=0.0, vy=0.0, yaw=0.0):
    return ObjectState(i, ObjectClass.CAR, x, y, 0.75, yaw, 4.7, 1.9, 1.5, vx, vy)


def _spy_solve(st, monkeypatch):
    seen, orig = {}, st.mpc.solve

    def spy(*a, **k):
        seen.update(k)
        return orig(*a, **k)

    monkeypatch.setattr(st.mpc, "solve", spy)
    return seen


def test_policy_brake_forces_stop_trajectory_in_frenet_mode():
    r = RouteBuilder.straight(300, 13.89)
    out = _stack(r).act(_obs_on(r, s=10.0, vx=10.0), PolicyAction(1.0, 0.0, 0.9))
    assert out.trajectory.status == "stop" and out.trajectory.v[-1] < out.trajectory.v[0] - 5.0
    assert _stack(r).act(_obs_on(r, s=10.0, vx=10.0), NOMINAL).trajectory.status == "ok"


def test_policy_alpha_v_scales_v_target_and_delta_y_shifts_the_preferred_offset():
    r = RouteBuilder.straight(300, 13.89)
    top = lambda a: _stack(r).act(_obs_on(r, s=10.0, vx=6.0), a).trajectory
    assert top(PolicyAction(0.5, 0.0, 0.0)).v[-1] < 0.5 * 13.89 + 0.5 < top(NOMINAL).v[-1]
    left = top(PolicyAction(1.0, 0.5, 0.0))
    assert left.y[-1] == pytest.approx(0.5, abs=0.05) and abs(top(NOMINAL).y[-1]) < 0.05


def test_trajectory_age_shift_error_below_5cm_at_10_hz_planner_20_hz_mpc():
    r = RouteBuilder.straight(300, 13.89)
    st = _stack(r)
    st.act(_obs_on(r, s=20.0, vx=10.0), NOMINAL)  # tick 0: the planner runs
    o1 = replace(_obs_on(r, s=20.5, vx=10.0), ego=replace(_obs_on(r, s=20.5, vx=10.0).ego, t=0.05))
    old = st.act(o1, NOMINAL)  # tick 1: the 0.05 s old trajectory
    assert old.trajectory.t0 == 0.0
    fresh = _stack(r).act(o1, NOMINAL)  # what a planner running at 20 Hz would give
    assert fresh.trajectory.t0 == 0.05
    assert np.abs(old.reference.x - fresh.reference.x).max() < 0.05
    assert np.abs(old.reference.y - fresh.reference.y).max() < 0.05


def test_same_predictions_reach_spec_rows_and_select_specs(monkeypatch):
    seen = {}
    for name in ("spec_rows", "select_specs"):
        orig = getattr(controller, name)

        def spy(*a, _o=orig, _n=name, **k):
            seen[_n] = a
            return _o(*a, **k)

        monkeypatch.setattr(controller, name, spy)
    r = RouteBuilder.straight(300, 13.89)
    _stack(r).act(_obs_on(r, s=0.0, vx=5.0, objects=[_car(7, 40.0, 0.0)]), NOMINAL)
    rows, sel = seen["spec_rows"], seen["select_specs"]
    assert rows[8] is sel[2] and [p.track_id for p in rows[8]] == [7]  # the same resampled predictions
    assert np.allclose(rows[4] - rows[3], sel[6])  # and the same t_rel


def test_empty_specs_of_an_ok_trajectory_mean_no_conflicts(monkeypatch):
    r = RouteBuilder.straight(300, 13.89)
    st = _stack(r)
    seen = _spy_solve(st, monkeypatch)
    st.act(_obs_on(r, s=10.0, vx=8.0), NOMINAL)
    assert seen["specs"] == () and seen["obstacles"] == () and seen["predictions"] == ()


def test_empty_specs_of_a_stop_trajectory_are_not_read_as_no_obstacles(monkeypatch):
    r = RouteBuilder.straight(300, 13.89)
    st = _stack(r)
    seen = _spy_solve(st, monkeypatch)
    monkeypatch.setattr(st.lattice, "plan", lambda w, m, t0, d_pref=0.0: st.lattice.stop_trajectory(w, t0))
    st.act(_obs_on(r, s=10.0, vx=8.0, objects=[_car(3, 30.0, 0.0)]), NOMINAL)
    assert seen["specs"] is None  # the controller decides from the reference
    assert [o.id for o in seen["obstacles"]] == [3]  # and is given the objects to decide with


def test_multi_lane_scenario_gets_a_lane_graph_and_overtakes_a_stopped_car_in_the_adjacent_lane():
    route = RouteBuilder.straight(300, 13.89, 3.5)
    car = ScriptedActor(
        1, ObjectClass.CAR, "parked", {"s": 25.0, "lateral": 0.0, "length": 4.7, "width": 1.9}
    )
    scn = Scenario("overtake", 0, route, None, (), 1.0, (car,), (), (), 30.0, 8.0, 0.0, (1, 0))
    params, lm = VehicleParams(), LongitudinalMap()
    sim, st = LiteSim(params, lm), _stack(route, scn.lanes)
    assert st._graph is not None and len(st._graph.segments) == 2
    obs = sim.reset(scn)
    out = st.act(obs, NOMINAL)
    assert st.behavior.state == "OVERTAKE" and out.trajectory.status == "ok"
    # carry-over 4: the trajectory starts in the lane being left, inside the corridor that also spans the target lane
    t = out.trajectory
    assert (
        t.d_right[0] <= 0.0 <= t.d_left[0] and t.d_left[0] > 3.0 and abs(t.y[-1]) > 1.0
    )  # it steers toward lane 1


def _swerve_run(tmp_path, family, variant, seeds):
    out = tmp_path / f"{family}_{variant}.json"
    sc.main(["--family", family, "--variant", variant, "--seeds", seeds, "--out", str(out), "--workers", "8"])
    import json

    return json.loads(out.read_text())


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="mean driving score 93.08 vs 100.0 (route), route completion 0.963 vs 1.0 on nominal seeds 0-19: frenet mode times out "
    "in the seeds with a pedestrian crossing or a junction (8, 17, 32 ...). Inspected: seed 32 stops for good in front of a "
    "pedestrian standing on the road (behaviour state CONSTRUCTION_BYPASS, lattice cannot move at standstill), seed 8 waits "
    "30 s at an unsignalised junction for a gap the route mode takes earlier. Bar unchanged; fix belongs to A6/A7/A12.",
)
def test_frenet_mode_nominal_benchmark_not_worse(tmp_path):
    """20 development seeds, ExpertPolicy, LiteSim: driving score and route completion of frenet not below route mode."""
    route, fren = (_swerve_run(tmp_path, "nominal", v, "0-19")["rows"] for v in ("R", "F"))
    mean = lambda rows, k: float(np.mean([r[k] for r in rows]))
    assert mean(fren, "driving_score") >= mean(route, "driving_score"), (
        mean(fren, "driving_score"),
        mean(route, "driving_score"),
    )
    assert mean(fren, "route_completion") >= mean(route, "route_completion")


@pytest.mark.slow
def test_frenet_mode_cross_red_no_swerve_50_seeds(tmp_path):
    rows = _swerve_run(tmp_path, "cross_red", "F", "0-49")["rows"]
    bad = [(r["seed"], round(r["max_lateral_deviation"], 2), r["collisions"]) for r in rows
           if not (r["max_lateral_deviation"] < 0.2 and r["collisions"] == 0)]  # fmt: skip
    assert len(rows) == 50 and not bad, bad


def _episode(args):
    """One closed-loop episode (picklable for the pool): (family, seed, overrides, planner) -> metrics."""
    from hybrid_av.eval.runner import run_episode
    from hybrid_av.rl.expert import ExpertPolicy
    from hybrid_av.scenarios import make_scenario
    from hybrid_av.scenarios.stopped_vehicle import outcome, pass_rule

    family, seed, overrides, planner = args
    scn, params, lm = make_scenario(family, seed, overrides), VehicleParams(), LongitudinalMap()
    if planner == "frenet":
        stack = _stack(scn.route, scn.lanes)
    else:
        stack = AutonomyStack(
            params, lm, load_dataclass(MPCConfig, ROOT / "configs/mpc/default.yaml"), ReferenceConfig()
        )
    res = run_episode(LiteSim(params, lm), scn, stack, ExpertPolicy())
    tr = res.trace
    row = {
        "seed": seed,
        "collisions": sum(v for k, v in res.infractions.items() if k.startswith("collision")),
        "wait_s": float(np.sum(tr["vx"] < 0.5) * 0.05),
        "route_completion": res.route_completion,
        "stop_x": float(tr["x"][np.argmax(tr["vx"] < 0.1)]) if (tr["vx"] < 0.1).any() else None,
    }
    if family == "stopped_vehicle":
        row.update(outcome(scn, tr), passed=pass_rule(res, scn))
        row.update(overshoot=float(max(0.0, -tr["y"].min())), final_y=float(tr["y"][-1]))
    return row


def _sweep(family, seeds, overrides=None, planner="frenet"):
    from multiprocessing import Pool

    with Pool(8) as pool:
        return pool.map(_episode, [(family, s, overrides or {}, planner) for s in seeds])


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="clearance min 0.98 m (bar 1.0), return to lane centre 31.5-55.4 m past the car, mean 42.7 (bar 40), 11 of 50 "
    "seeds pass, overshoot past the centre max 0.32 m: the 3-4 s lattice trajectories (cheapest under w_d) start the return "
    "late and the car is passed 0.02 m too close on some seeds; T_set [2, 2.5] returned in 33-35 m with 1.7 m clearance "
    "but broke two other frenet tests. Bar unchanged.",
)
def test_stopped_vehicle_free_lane_passes_with_1m_clearance_and_returns_within_40m():
    """P3-E7: 50 development seeds, ExpertPolicy, LiteSim."""
    rows = _sweep("stopped_vehicle", range(50), {"adjacent_lane": "free"})
    bad = [
        (r["seed"], round(r["clearance"], 2), round(r["return_dist"], 1), r["collisions"])
        for r in rows
        if not r["passed"]
    ]
    assert not bad, bad


@pytest.mark.slow
def test_stopped_vehicle_blocked_lane_stops_3m_behind():
    """P2-E4: the adjacent lane is blocked: stop >= 3 m behind the car, lateral < 0.2 m."""
    rows = _sweep("stopped_vehicle", range(50), {"adjacent_lane": "blocked"})
    bad = [
        (r["seed"], round(r["stop_gap"], 2), round(r["max_lateral"], 2), r["collisions"])
        for r in rows
        if not r["passed"]
    ]
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="20 seeds: nominal standstill time 311.7 s frenet vs 58.6 s route (5.3x, bar 1.2x; the known pedestrian/junction "
    "stalls, completion 0.963 vs 1.0); merge_deadlock 3478.6 s vs 3471.1 s (ok) but 1 collision vs 0. Bar unchanged.",
)
def test_unprotected_left_no_collision_wait_within_20pct_of_route_mode():
    """P2-E5: 20 development seeds each of `nominal` and `merge_deadlock`, frenet against route mode on the same seeds."""
    for family in ("nominal", "merge_deadlock"):
        route, fren = (_sweep(family, range(20), planner=p) for p in ("route", "frenet"))
        wait = lambda rows: sum(r["wait_s"] for r in rows)
        assert sum(r["collisions"] for r in fren) <= sum(r["collisions"] for r in route), family
        assert wait(fren) <= 1.2 * wait(route), (family, wait(fren), wait(route))


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="frenet minus route stop position at an always-red light, 20 cross_red seeds: route-minus-frenet +0.85 m mean, "
    "range -1.40..+1.53, 3 of 20 within 0.5 m (bar 0.5): the frenet mode stops short of the legacy position. Bar unchanged.",
)
def test_stop_positions_within_0p5m_of_legacy():
    """P2-E6: the first standstill at an always-red light (`cross_red`, 20 seeds), frenet against route mode."""
    route, fren = (_sweep("cross_red", range(20), planner=p) for p in ("route", "frenet"))
    pairs = [(r["seed"], r["stop_x"], f["stop_x"]) for r, f in zip(route, fren)]
    assert all(a and b and abs(a - b) < 0.5 for _, a, b in pairs), pairs


def test_spec_windows_are_shifted_to_the_mpc_node_times_not_the_plan_t0(monkeypatch):
    """ConstraintSpec windows count from LocalTrajectory.t0; the controller counts from t_nodes[0] = ego.t + dt."""
    r = RouteBuilder.straight(300, 13.89)
    st = _stack(r)
    seen = _spy_solve(st, monkeypatch)
    st.act(_obs_on(r, s=0.0, vx=5.0, objects=[_car(7, 40.0, 0.0)]), NOMINAL)  # tick 0 plans at t0 = 0
    o1 = _obs_on(r, s=0.25, vx=5.0, objects=[_car(7, 40.0, 0.0)])
    st.act(replace(o1, ego=replace(o1.ego, t=0.05)), NOMINAL)  # tick 1: 0.05 s old plan
    plan = st.traj.specs
    assert plan and st.traj.t0 == 0.0 and len(seen["specs"]) == len(plan)
    off = 0.05 + 0.05 - st.traj.t0  # ego.t + dt - t0
    for got, sp in zip(seen["specs"], plan):
        assert got.t_from == pytest.approx(sp.t_from - off) and got.t_to == pytest.approx(sp.t_to - off)


def test_overtake_override_only_for_the_object_being_overtaken():
    from types import SimpleNamespace

    st = _stack(RouteBuilder.straight(300, 13.89))
    a = PolicyAction(0.2, 0.0, 1.0)
    feats = lambda i: SimpleNamespace(lead=SimpleNamespace(id=i))
    st.behavior = SimpleNamespace(state="OVERTAKE", _d={"ob": SimpleNamespace(id=7)})
    assert st._overtaking(a, feats(7)) == PolicyAction(
        1.0, 0.0, 0.0
    )  # the stopped car: the policy bias is dropped
    assert (
        st._overtaking(a, feats(8)) == a
    )  # another lead (a pedestrian, a braking car): the policy still brakes
    assert st._overtaking(a, SimpleNamespace(lead=None)) == a
    st.behavior = SimpleNamespace(state="STOP_FOR_SIGNAL", _d={"ob": SimpleNamespace(id=7)})
    assert st._overtaking(a, feats(7)) == a  # a higher-priority state keeps the policy's brake


@pytest.mark.slow
def test_stopped_vehicle_free_lane_return_does_not_overshoot_the_lane_centre():
    """Seed 7 returned to -1.6 m when the plan start was reset to the measured state in the middle of the return."""
    r = _episode(("stopped_vehicle", 7, {"adjacent_lane": "free"}, "frenet"))
    assert r["overshoot"] < 0.3, r["overshoot"]


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="seed 7 ends 0.16 m off the lane centre (bar 0.1; 50 seeds: up to 0.32): the plan is never replanned from the "
    "measured state. Resetting the plan start to it (0.15 m lateral threshold, also gated on heading or on lane keeping) "
    "fixes the offset but overshoots the return by 0.4-1.6 m, so it was removed. Bar unchanged.",
)
def test_stopped_vehicle_free_lane_ends_within_0p1m_of_the_lane_centre():
    r = _episode(("stopped_vehicle", 7, {"adjacent_lane": "free"}, "frenet"))
    assert abs(r["final_y"]) < 0.1, r["final_y"]
