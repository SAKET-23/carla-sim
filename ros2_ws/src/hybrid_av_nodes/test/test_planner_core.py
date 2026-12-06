import math

import numpy as np
from hybrid_av_nodes.planner_core import PlannerCore

from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.types import EgoState, ObjectClass, ObjectState, TrafficContext, TrafficLightState
from hybrid_av.vehicle.params import VehicleParams

CTX = TrafficContext(TrafficLightState.NONE, math.inf, math.inf, math.inf, 13.89, 3.5, 0.0, 0.1)


def core(lanes=2):
    return PlannerCore(LaneGraph.synthetic(3, 1, lanes, block_m=400.0), VehicleParams())


def ego_on(c, seg=0, s=20.0, vx=8.0, t=0.0):
    p = c.gp.graph.segments[seg].center
    i = int(np.searchsorted(np.cumsum(np.r_[0, np.hypot(*np.diff(p, axis=0).T)]), s))
    d = p[i + 1] - p[i]
    return EgoState(
        t=t, x=float(p[i, 0]), y=float(p[i, 1]), psi=float(np.arctan2(d[1], d[0])), vx=vx, vy=0, r=0
    )


def goal_ahead(c, ego):
    return (ego.x + 150.0 * math.cos(ego.psi), ego.y + 150.0 * math.sin(ego.psi))


def test_set_goal_returns_plan_with_length():
    c = core()
    e = ego_on(c)
    plan = c.set_goal(e, goal_ahead(c, e))
    assert plan is not None and plan.route.length > 100.0 and c.plan is plan


def test_set_goal_unreachable_returns_none():
    c = core()
    e = ego_on(c)
    g = goal_ahead(c, e)
    c.gp.block(c.gp.graph.nearest_segment(*g))
    assert c.set_goal(e, g) is None and c.plan is None


def test_step_gives_41_point_trajectory_and_nan_free_maneuver():
    c = core()
    e = ego_on(c)
    c.set_goal(e, goal_ahead(c, e))
    m, tr, new_plan = c.step(e, (), CTX)
    assert m.state == "LANE_FOLLOW" and m.s_stop is None and new_plan is None
    assert len(tr.x) == 41 and tr.t0 == e.t and tr.status == "ok"
    assert np.isfinite(tr.d_left).all() and np.isfinite(tr.d_right).all()
    assert tr.x[-1] > e.x + 20.0


def test_step_without_goal_raises():
    c = core()
    try:
        c.step(ego_on(c), (), CTX)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_lead_vehicle_slows_the_trajectory():
    c = core(lanes=1)  # no lane to overtake into
    e = ego_on(c)
    c.set_goal(e, goal_ahead(c, e))
    lead = ObjectState(1, ObjectClass.CAR, e.x + 25.0 * math.cos(e.psi), e.y + 25.0 * math.sin(e.psi),
                       0.0, e.psi, 4.5, 2.0, 1.5, 5.0 * math.cos(e.psi), 5.0 * math.sin(e.psi), pos_cov=np.eye(2) * 0.1)  # fmt: skip
    _, free, _ = c.step(e, (), CTX)
    _, held, _ = c.step(e, (lead,), CTX)
    assert held.v[-1] < free.v[-1] - 1.0
