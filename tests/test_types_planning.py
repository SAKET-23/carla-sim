import dataclasses

import numpy as np
import pytest

from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import (
    ConstraintSpec,
    Corridor,
    Costmap,
    EgoState,
    Hypothesis,
    LanePlan,
    LaneSegment,
    LocalTrajectory,
    Maneuver,
    ObjectClass,
    ObjectState,
    OddStatus,
    PredictedObject,
    TrafficContext,
    TrafficLightState,
)

K = 41


def _route() -> Route:
    return RouteBuilder.from_waypoints(np.array([[0.0, 0.0], [50.0, 0.0]]), 10.0, 3.5)


def _plan() -> LanePlan:
    return LanePlan((1, 2), _route(), ("follow", "lane_change_left"), (50.0, 0.0), ((5.0, 20.0, 2),))


def _traj(n=K) -> LocalTrajectory:
    z = np.zeros(n)
    return LocalTrajectory(z, z, z, z, z, z, z, "ok", 0.0, 0.0, z, z, ())


def _ctx() -> TrafficContext:
    return TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 10.0, 3.5, 0.0, 1.0)


def _all():
    z = np.zeros(3)
    h = Hypothesis(1.0, np.zeros(31), np.zeros(31), np.zeros(31), np.zeros(31))
    return [
        LaneSegment(1, 1, -1, np.zeros((2, 2)), np.zeros(2), 10.0, "driving", True, False),
        _plan(),
        Maneuver("follow", 1, 10.0, None),
        _traj(),
        ConstraintSpec(1, 0, "yield", 5.0, 0.0, 1.0),
        Corridor(np.zeros((3, 2)), np.zeros(3), np.zeros((3, 2)), np.zeros(3)),
        h,
        PredictedObject(1, ObjectClass.CAR, (4.0, 2.0, 1.5), (h,)),
        Costmap(np.zeros((2, 2), np.uint8), np.zeros((2, 2), bool), z[:0], z[:0], 0.2, (0.0, 0.0), 0.0),
        OddStatus(True, (), 1.0, 0.0),
        WorldModel(
            EgoState(0, 0, 0, 0, 0, 0, 0),
            _plan(),
            1,
            (),
            (),
            None,
            _ctx(),
            1.0,
            OddStatus(True, (), 1.0, 0.0),
        ),
    ]


@pytest.mark.parametrize("x", _all(), ids=lambda x: type(x).__name__)
def test_new_types_are_frozen_and_slotted(x):
    assert not hasattr(x, "__dict__")
    f = dataclasses.fields(x)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(x, f, getattr(x, f))


def test_lane_plan_segments_and_cues_same_length():
    p = _plan()
    assert len(p.segments) == len(p.cues)


def test_lane_plan_route_is_legacy_route():
    assert isinstance(_plan().route, Route)


def test_lane_plan_windows_are_triples():
    assert all(len(w) == 3 for w in _plan().windows)


def test_maneuver_defaults():
    m = Maneuver("follow", 1, 10.0, None)
    assert m.allow_leave_lane is False and m.s_deadline is None and m.s_stop is None


def test_local_trajectory_arrays_same_length_41():
    t = _traj()
    arrs = [t.t, t.x, t.y, t.psi, t.v, t.kappa, t.a, t.d_left, t.d_right]
    assert {len(a) for a in arrs} == {K}


def test_constraint_spec_kinds():
    from typing import get_args, get_type_hints

    kinds = get_args(get_type_hints(ConstraintSpec)["kind"])
    assert set(kinds) == {"yield", "keep_left", "keep_right"} and "go" not in kinds


def test_object_state_yaw_rate_default_keeps_old_constructors():
    o = ObjectState(1, ObjectClass.CAR, 0.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 1.0, 0.0)
    assert o.yaw_rate == 0.0


def test_world_model_holds_plan_and_predictions():
    wm = _all()[-1]
    assert isinstance(wm.plan, LanePlan) and wm.predictions == () and wm.lane == 1
