import numpy as np

from hybrid_av.planning.behavior import ORDER, BehaviorPlanner
from hybrid_av.planning.global_planner import GlobalPlanner
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import (
    EgoState,
    Hypothesis,
    LanePlan,
    ObjectClass,
    OddStatus,
    PredictedObject,
    TrafficContext,
    TrafficLightState,
)

T31 = np.arange(31) * 0.1
GR = LaneGraph.synthetic(3, 1, 3, block_m=400.0)
LANE = {
    k: next(
        i
        for i, s in GR.segments.items()
        if abs(s.center[0, 0] - 14.5) < 1e-6 and abs(s.center[0, 1] + (k + 0.5) * 3.5) < 1e-6
    )
    for k in range(3)
}
YK = {k: -(k + 0.5) * 3.5 for k in range(3)}  # lane k centre line y (k = 0 leftmost, eastbound)
ROUTE = {k: RouteBuilder.from_waypoints(GR.segments[LANE[k]].center, 15.0, 3.5) for k in range(3)}
NONE = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 15.0, 3.5, 0.0, 1.0)
GP = GlobalPlanner(GR)
LC_PLAN = GP.plan(100.0, YK[1], 0.0, (380.0, YK[0]))  # lane 1 -> lane 0, window (0, 50.2, lane 0)


def traffic(**kw):
    return TrafficContext(*[kw.get(f, getattr(NONE, f)) for f in TrafficContext.__dataclass_fields__])


def obj(tid, x0, y0, vx=0.0, vy=0.0, size=(4.5, 1.9, 1.5)):
    psi = np.arctan2(vy, vx) if vx or vy else 0.0
    h = Hypothesis(1.0, x0 + vx * T31, y0 + vy * T31, np.full(31, psi), np.zeros(31))
    return PredictedObject(tid, ObjectClass.CAR, size, (h,))


def world(k=1, x=100.0, y=None, v=10.0, preds=(), plan=None, tr=NONE, mu=1.0, lane=None, psi=0.0):
    y = YK[k] if y is None else y
    plan = plan or LanePlan((LANE[k],), ROUTE[k], ("follow",), (380.0, YK[k]), ())
    ego = EgoState(0.0, x, y, psi, v, 0.0, 0.0)
    return WorldModel(
        ego,
        plan,
        LANE[k] if lane is None else lane,
        (),
        tuple(preds),
        None,
        tr,
        mu,
        OddStatus(True, (), mu, 0.0),
    )


def on_plan(s, **kw):
    x, y, psi = (float(LC_PLAN.route.sample(np.array([s]))[q][0]) for q in ("x", "y", "psi"))
    return dict(x=x, y=y, psi=psi, plan=LC_PLAN, lane=LANE[1], **kw)


def bp(**kw):
    return BehaviorPlanner(graph=GR, global_planner=GP, **kw)


def step(p, w, t=0.0, **kw):
    return p.step(w, t, **kw)


# --- LANE_FOLLOW ---
def test_follow_is_default():
    assert step(BehaviorPlanner(), world()).state == "LANE_FOLLOW"


def test_follow_targets_current_lane_and_limit():
    m = step(BehaviorPlanner(), world(k=2))
    assert (m.target_lane, m.v_target, m.s_stop) == (LANE[2], 15.0, None)


def test_follow_slows_behind_lead_to_headway_1p8s():
    v = lambda lead_x: step(BehaviorPlanner(), world(preds=[obj(1, lead_x, YK[1], vx=5.0)])).v_target
    at_headway = 100.0 + (5.0 + 1.8 * 5.0) + 4.6  # bumper gap = d_min + 1.8 * v_lead
    assert abs(v(at_headway) - 5.0) < 1e-6
    assert v(at_headway - 5.0) < 5.0 < v(at_headway + 5.0)


# --- LANE_CHANGE ---
def test_lane_change_entered_inside_window_when_gap_ok():
    m = step(bp(), world(**on_plan(5.0)))
    assert (m.state, m.target_lane, m.s_deadline) == ("LANE_CHANGE_L", LANE[0], LC_PLAN.windows[0][1])


def test_lane_change_not_entered_when_follower_gap_too_small():
    f = obj(1, 90.0, YK[0], vx=15.0)  # in the target lane, 10 m behind, faster
    assert step(bp(), world(**on_plan(5.0), preds=[f])).state == "LANE_FOLLOW"


def test_lane_change_not_entered_outside_window():
    assert step(bp(), world(x=200.0, plan=LC_PLAN, lane=LANE[1], y=YK[1])).state == "LANE_FOLLOW"


def test_route_lane_change_picks_window_of_next_segment():
    # P1-C1: windows list every acceptable lane; decoy window for lane 2 first, the planned one (lane 0) later
    plan = LanePlan(
        LC_PLAN.segments,
        LC_PLAN.route,
        LC_PLAN.cues,
        LC_PLAN.goal,
        ((0.0, 20.0, LANE[2]), (22.0, 80.0, LANE[0])),
    )
    kw = lambda s: dict(on_plan(s), plan=plan)
    assert step(bp(), world(**kw(10.0))).state == "LANE_FOLLOW"  # inside the decoy window only
    m = step(bp(), world(**kw(30.0)))
    assert (m.state, m.target_lane, m.s_deadline) == ("LANE_CHANGE_L", LANE[0], 80.0)


def test_merge_cue_is_lane_change_with_reason_merge():
    plan = LanePlan(LC_PLAN.segments, LC_PLAN.route, ("merge", "follow"), LC_PLAN.goal, LC_PLAN.windows)
    p = bp()
    m = step(p, world(**dict(on_plan(5.0), plan=plan)))
    assert (m.state, m.target_lane, m.s_deadline) == ("LANE_CHANGE_L", LANE[0], LC_PLAN.windows[0][1])
    assert p._d["reason"] == "merge"
    f = obj(1, 90.0, YK[0], vx=15.0)  # gap blocked
    assert step(bp(), world(**dict(on_plan(5.0), plan=plan), preds=[f])).state == "LANE_FOLLOW"


def test_lane_change_completes_when_lateral_error_small():
    p = bp()
    assert step(p, world(**on_plan(5.0)), 0.0).state == "LANE_CHANGE_L"
    done = world(x=130.0, y=YK[0], plan=LC_PLAN, lane=LANE[1])
    assert step(p, done, 0.1).state == "LANE_CHANGE_L"  # on the new centre line, timer starts
    assert step(p, done, 0.5).state == "LANE_CHANGE_L"
    assert step(p, done, 0.7).state == "LANE_FOLLOW"
    assert not p.replan_needed  # a route change is already in the plan


def test_lane_change_aborts_when_gap_closes_before_crossing():
    p = bp()
    step(p, world(**on_plan(5.0)), 0.0)
    f = obj(1, 105.0 - 8.0, YK[0], vx=15.0)
    assert step(p, world(**on_plan(5.0), preds=[f]), 0.1).state == "LANE_FOLLOW"


def test_lane_change_does_not_abort_after_crossing_line():
    p = bp()
    step(p, world(**on_plan(5.0)), 0.0)
    w = world(
        x=110.0, y=-3.4, plan=LC_PLAN, lane=LANE[1], preds=[obj(1, 100.0, YK[0], vx=15.0)]
    )  # |lateral| 1.85 > 1.75
    assert step(p, w, 0.1).state == "LANE_CHANGE_L"


def slow_lead_world(lane_k=1, **kw):
    return world(k=lane_k, preds=[obj(1, 125.0, YK[lane_k], vx=8.0)], **kw)  # 8 m/s < 0.7 * 15


def test_slow_lead_triggers_change_only_after_5s():
    p = bp()
    for i in range(50):
        assert step(p, slow_lead_world(), i * 0.1).state == "LANE_FOLLOW"
    m = step(p, slow_lead_world(), 5.0)
    assert (m.state, m.target_lane, m.s_deadline) == ("LANE_CHANGE_L", LANE[0], None)


def test_optional_change_replans_into_the_new_lane():
    p = bp()
    for i in range(51):
        step(p, slow_lead_world(), i * 0.1)
    old = slow_lead_world().plan
    arrived = world(k=0, x=140.0, plan=old, lane=LANE[1], preds=[obj(1, 165.0, YK[0], vx=8.0)])
    for t in (5.1, 5.7):
        m = step(p, arrived, t)
    assert m.state == "LANE_FOLLOW" and p.replan_needed
    # 3.5 m off the old route does not exceed replan_lateral_m: needs_replan alone would never fire
    assert (
        GP.needs_replan((140.0, YK[0]), old, 20.0) is None
        and GP.needs_replan((140.0, YK[0]), old, 40.0) is None
    )
    assert (
        step(p, arrived, 6.0).state == "LANE_FOLLOW"
    )  # until the plan is replaced the slow lead must not re-trigger
    new = p.replan(arrived)
    assert new.segments[0] == LANE[0] and not p.replan_needed


# --- OVERTAKE ---
def stopped(x=160.0, k=1, tid=7):
    return obj(tid, x, YK[k], size=(4.5, 1.9, 1.5))


def test_overtake_needs_free_distance_pass_plus_return():
    w = lambda *blockers: world(x=140.0, v=8.0, preds=[stopped(), *blockers])
    assert step(bp(), w()).target_lane == LANE[0] and step(bp(), w()).state == "OVERTAKE"  # left free
    assert (
        step(bp(), w(obj(8, 190.0, YK[0]))).target_lane == LANE[2]
    )  # left blocked within pass + return: right
    assert (
        step(bp(), w(obj(8, 190.0, YK[0]), obj(9, 190.0, YK[2]))).state == "LANE_FOLLOW"
    )  # no free lane: stay behind
    assert step(bp(), w(obj(8, 240.0, YK[0]))).target_lane == LANE[0]  # beyond pass + return distance


def test_overtake_returns_to_original_lane():
    p = bp()
    assert step(p, world(x=140.0, v=8.0, preds=[stopped()]), 0.0).target_lane == LANE[0]
    alongside = world(k=0, x=160.0, v=8.0, preds=[stopped()], lane=LANE[0])
    assert step(p, alongside, 1.0).target_lane == LANE[0]  # not clear of the obstacle yet
    past = world(k=0, x=175.0, v=8.0, preds=[stopped()], lane=LANE[0])
    assert (step(p, past, 2.0).state, step(p, past, 2.0).target_lane) == ("OVERTAKE", LANE[1])  # return
    back = world(k=1, x=185.0, v=8.0, preds=[stopped()])
    assert step(p, back, 3.5).state == "LANE_FOLLOW"  # back in the original lane


def test_overtake_stays_out_until_clear_of_the_whole_row_of_obstacles():
    """A row of cones: clear of the first one is not clear of the row (the car would return into the next cone)."""
    cones = [stopped(), stopped(172.0, tid=8)]
    p = bp()
    assert step(p, world(x=140.0, v=8.0, preds=cones), 0.0).target_lane == LANE[0]
    past_first = world(k=0, x=175.0, v=8.0, preds=cones, lane=LANE[0])
    assert step(p, past_first, 2.0).target_lane == LANE[0]  # cone 8 is 3 m behind the front bumper only
    assert 8 in p._d["row"]
    past_all = world(k=0, x=190.0, v=8.0, preds=cones, lane=LANE[0])
    assert step(p, past_all, 3.0).target_lane == LANE[1]


# --- YIELD, UNPROTECTED_TURN ---
def crossing(arrive_s, tid=3):
    """Car crossing the route (heading -y) at x = 135 that is in the conflict band `arrive_s` after now."""
    return obj(tid, 135.0, YK[1] + 4.0 + 8.0 * arrive_s, vy=-8.0)


def test_yield_enters_on_predicted_conflict():
    w = world(preds=[crossing(2.5)], tr=traffic(dist_to_junction=30.0))
    m = step(BehaviorPlanner(), w)
    assert m.state == "YIELD" and abs(m.s_stop - (ROUTE[1].project(100.0, YK[1]).s + 30.0)) < 1e-6
    assert step(BehaviorPlanner(), world(preds=[crossing(2.5)])).state == "LANE_FOLLOW"  # no junction ahead


def test_yield_exits_when_zone_clear_for_crossing_time():
    tr = traffic(dist_to_junction=30.0)
    # ego window: arrival 3 s, crossing 3.83 s, margin 1 s -> [2.0, 7.83] s
    assert step(BehaviorPlanner(), world(preds=[crossing(7.0)], tr=tr)).state == "YIELD"
    assert step(BehaviorPlanner(), world(preds=[crossing(8.5)], tr=tr)).state == "LANE_FOLLOW"
    p = BehaviorPlanner()
    step(p, world(preds=[crossing(2.5)], tr=tr), 0.0)
    assert step(p, world(tr=tr), 1.5).state == "LANE_FOLLOW"


def test_min_dwell_prevents_immediate_reentry():
    tr, p = traffic(dist_to_junction=30.0), BehaviorPlanner()
    step(p, world(preds=[crossing(2.5)], tr=tr), 0.0)
    assert step(p, world(tr=tr), 0.5).state == "YIELD"  # clear already, held for the 1 s dwell
    assert step(p, world(tr=tr), 1.0).state == "LANE_FOLLOW"


def turn_world(arrive_s):
    plan = LanePlan((LANE[1], 999), ROUTE[1], ("follow", "turn_left"), (380.0, YK[1]), ())
    zone_end = 100.0 + 2.0 + 10.0  # ego stopped 2 m before the zone; oncoming car on the path
    return world(
        v=0.0,
        plan=plan,
        tr=traffic(dist_to_junction=2.0),
        preds=[obj(5, zone_end + 10.0 * arrive_s, YK[1], vx=-10.0)],
    )


def test_unprotected_turn_waits_then_goes_at_gap_crossing_plus_1p5s():
    # window = crossing time sqrt(2 * 14.7 / 2) = 3.83 s + 1.5 s
    p = BehaviorPlanner()
    m = step(p, turn_world(6.0), 0.0)
    assert m.state == "UNPROTECTED_TURN" and m.s_stop is not None
    assert step(p, turn_world(6.6), 1.5).state == "LANE_FOLLOW"  # gap > crossing + 1.5: go
    assert step(p, turn_world(2.0), 1.6).state == "LANE_FOLLOW"  # committed: no second stop in this junction


# --- signals ---
def test_stop_for_signal_red():
    s0 = ROUTE[1].project(100.0, YK[1]).s
    m = step(BehaviorPlanner(), world(tr=traffic(light_state=TrafficLightState.RED, dist_to_stop_line=30.0)))
    assert m.state == "STOP_FOR_SIGNAL" and abs(m.s_stop - (s0 + 30.0)) < 1e-6
    assert (
        step(
            BehaviorPlanner(), world(tr=traffic(light_state=TrafficLightState.GREEN, dist_to_stop_line=30.0))
        ).s_stop
        is None
    )


def test_stop_for_signal_yellow_proceeds_if_cannot_stop_comfortably():
    y = lambda d: step(
        BehaviorPlanner(), world(tr=traffic(light_state=TrafficLightState.YELLOW, dist_to_stop_line=d))
    )
    assert y(20.0).state == "LANE_FOLLOW"  # 10 m/s needs 25 m at 2 m/s2
    assert y(30.0).state == "STOP_FOR_SIGNAL"


def test_stop_sign_dwell_then_go():
    p = BehaviorPlanner()
    assert step(p, world(tr=traffic(dist_to_stop_sign=20.0)), 0.0).state == "STOP_FOR_SIGNAL"
    at_line = world(v=0.0, tr=traffic(dist_to_stop_sign=0.5))
    assert step(p, at_line, 1.0).state == "STOP_FOR_SIGNAL"
    assert step(p, at_line, 2.9).state == "STOP_FOR_SIGNAL"
    assert step(p, at_line, 3.0).state == "LANE_FOLLOW"


# --- CONSTRUCTION_BYPASS ---
def test_construction_bypass_only_with_predicted_free_adjacent_lane():
    cone = obj(7, 120.0, YK[1])
    oncoming = obj(8, 160.0, YK[1] + 3.5, vx=-10.0)
    w = lambda *o: world(v=8.0, preds=[cone, *o])
    assert step(BehaviorPlanner(), w(oncoming)).state == "LANE_FOLLOW"
    assert step(BehaviorPlanner(), w()).state == "CONSTRUCTION_BYPASS"


def test_construction_bypass_sets_allow_leave_lane():
    m = step(BehaviorPlanner(), world(v=8.0, preds=[obj(7, 120.0, YK[1])]))
    assert m.allow_leave_lane and m.state == "CONSTRUCTION_BYPASS"
    assert not step(BehaviorPlanner(), world()).allow_leave_lane


# --- supervisor ---
def test_tor_fallback_keeps_lane_and_cuts_speed_20pct():
    m = step(BehaviorPlanner(), world(k=2), supervisor="tor")
    assert (m.state, m.target_lane, m.v_target) == ("TOR_FALLBACK", LANE[2], 12.0)


def test_mrm_targets_shoulder_and_limits_decel_to_min_3_and_friction():
    s0 = ROUTE[1].project(100.0, YK[1]).s

    def decel(mu):
        m = step(BehaviorPlanner(), world(mu=mu), supervisor="mrm", shoulder=77)
        return 100.0 / (2 * (m.s_stop - s0))

    m = step(BehaviorPlanner(), world(), supervisor="mrm", shoulder=77)
    assert (m.state, m.target_lane) == ("MRM_PULLOVER", 77)
    assert abs(decel(1.0) - 3.0) < 1e-9 and abs(decel(0.35) - 0.7 * 0.35 * 9.81) < 1e-9


def test_priority_order():
    assert ORDER == (
        "MRM_PULLOVER",
        "TOR_FALLBACK",
        "STOP_FOR_SIGNAL",
        "YIELD",
        "UNPROTECTED_TURN",
        "CONSTRUCTION_BYPASS",
        "OVERTAKE",
        "LANE_CHANGE",
        "LANE_FOLLOW",
    )
    cone = obj(7, on_plan(5.0)["x"] + 20.0, on_plan(5.0)["y"])  # stopped car ahead: OVERTAKE
    cross = obj(3, on_plan(5.0)["x"] + 35.0, YK[1] + 4.0 + 20.0, vy=-8.0)  # conflict at the junction: YIELD
    red = traffic(light_state=TrafficLightState.RED, dist_to_stop_line=40.0, dist_to_junction=30.0)

    def first(preds, tr, **kw):
        return step(bp(), world(**on_plan(5.0, v=8.0), preds=preds, tr=tr), **kw).state

    assert first([cone, cross], red, supervisor="mrm") == "MRM_PULLOVER"
    assert first([cone, cross], red, supervisor="tor") == "TOR_FALLBACK"
    assert first([cone, cross], red) == "STOP_FOR_SIGNAL"
    no_light = traffic(dist_to_junction=30.0)
    assert first([cone, cross], no_light) == "YIELD"
    assert first([cone], no_light) == "OVERTAKE"
    assert first([], no_light) == "LANE_CHANGE_L"
    assert step(BehaviorPlanner(), world(preds=[], tr=no_light)).state == "LANE_FOLLOW"


def test_step_is_deterministic():
    def run():
        p, out = bp(), []
        for i in range(60):
            out.append(step(p, slow_lead_world(), i * 0.1))
        return out

    assert run() == run()


def test_behavior_yaml_matches_defaults():
    from pathlib import Path

    from hybrid_av.config import load_dataclass
    from hybrid_av.planning.behavior import BehaviorConfig

    root = Path(__file__).resolve().parents[2]
    assert load_dataclass(BehaviorConfig, root / "configs/planning/behavior.yaml") == BehaviorConfig()
