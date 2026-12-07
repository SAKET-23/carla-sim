import dataclasses
import math

import numpy as np
import pytest

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.lanes import LaneSet
from hybrid_av.sim.litesim.rules import RuleChecker, off_road_lateral
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.params import VehicleParams

R = RouteBuilder.straight(200, 13.89)  # lane_width 3.5, heading +x, left normal +y


def test_lane_pose_offsets_by_width():
    ls = LaneSet(R, n_left=1, n_right=1)
    x0, y0, p0 = ls.pose(50.0, 0)
    x1, y1, p1 = ls.pose(50.0, 1)
    assert (x1, y1, p1) == pytest.approx((x0, y0 + 3.5, p0))
    assert ls.pose(50.0, -1)[1] == pytest.approx(y0 - 3.5)


def test_lane_of_roundtrip():
    ls = LaneSet(R, n_left=2, n_right=1)
    for k in range(-1, 3):
        assert ls.lane_of(*ls.pose(80.0, k)[:2]) == k


def test_outside_road_is_none():
    ls = LaneSet(R, n_left=1, n_right=0)
    assert ls.lane_of(50.0, 3.5 + 1.76) is None  # beyond the left edge at 1.5 * 3.5 = 5.25
    assert ls.lane_of(50.0, -1.76) is None
    assert ls.lane_of(50.0, -1.7) == 0


def test_curved_route_offsets_follow_normal():
    arc = RouteBuilder.arc(50.0, math.pi / 2, 10.0)
    ls = LaneSet(arc, n_left=1)
    x0, y0, p0 = ls.pose(30.0, 0)
    x1, y1, p1 = ls.pose(30.0, 1)
    assert p1 == pytest.approx(p0)
    assert (x1 - x0, y1 - y0) == pytest.approx((-3.5 * math.sin(p0), 3.5 * math.cos(p0)))
    assert ls.lane_of(x1, y1) == 1


def test_scenario_lanes_default_keeps_existing_scenarios():
    for fam in ("nominal", "wet_curve", "merge_deadlock"):
        assert make_scenario(fam, 0).lanes == (0, 0)


def _sc(lanes, actors=()):
    return Scenario("t", 0, R, None, (), 1.0, actors, (), (), 600.0, 10, lanes=lanes)


def _ego(y):
    return EgoState(0, 50.0, y, 0, 10, 0, 0)


def test_static_obstacle_blocks_and_collides_as_static():
    obs = ScriptedActor(
        1, ObjectClass.CAR, "static_obstacle", {"s": 60, "lateral": 0, "length": 4.5, "width": 1.9}
    )
    o = ObjectState(1, ObjectClass.CAR, 60.0, 0, 0, 0, 4.5, 1.9, 1.5, 0, 0)
    rc = RuleChecker(_sc((0, 0), (obs,)), R, VehicleParams())
    assert rc.update(0, EgoState(0, 57.0, 0, 0, 10, 0, 0), 57.0, 0, [o]).collision == "static"


def test_off_road_uses_the_whole_road_with_lanes():
    p = VehicleParams()
    lat = 3.5  # centre of lane +1
    assert not RuleChecker(_sc((1, 0)), R, p).update(0, _ego(lat), 50.0, lat, []).off_road
    assert RuleChecker(_sc((0, 0)), R, p).update(0, _ego(lat), 50.0, lat, []).off_road
    far = 3.5 * 1.5 + p.width / 2 + 0.1  # past the left road edge plus half the car
    assert RuleChecker(_sc((1, 0)), R, p).update(0, _ego(far), 50.0, far, []).off_road


def test_off_road_lateral_default_is_single_lane_rule():
    assert off_road_lateral(2.8, 3.5, 1.9) and not off_road_lateral(2.6, 3.5, 1.9)
    assert not off_road_lateral(-6.0, 3.5, 1.9, n_right=1) and off_road_lateral(-7.3, 3.5, 1.9, n_right=1)


def test_scenario_lanes_replace_keeps_tuple():
    assert dataclasses.replace(make_scenario("nominal", 0), lanes=(1, 1)).lanes == (1, 1)
    assert np.isfinite(R.length)
