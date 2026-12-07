import dataclasses

import numpy as np
import pytest

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, ObjectState, PolicyAction
from hybrid_av.types import TrafficLightState as L
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.test_stack import _obs_on

STOP = PolicyAction(0.0, 0.0, 1.0)  # what the shipped policy asks while it waits for a gap


def _out(a, ttc, s=96.0, vx=0.0, stack=None, far_ttc=None, extra=(), light=None, dist=None):
    """Ego at s on a straight route, junction entry at 100, a car 10 m/s crossing the route at s = 105, `ttc` s away."""
    r = stack.route if stack else RouteBuilder.straight(200.0, 11.11)
    st = stack or AutonomyStack(
        VehicleParams(),
        LongitudinalMap(),
        MPCConfig(),
        ReferenceConfig(),
        junction_yield=True,
        occlusion_cap=True,
        gap_accept_a=a,
    )
    if stack is None:
        st.reset(r)
    car = ObjectState(1, ObjectClass.CAR, 105.0, 10.0 * ttc, 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -10.0)
    far = (
        [ObjectState(2, ObjectClass.CAR, 108.0, 10.0 * far_ttc, 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -10.0)]
        if far_ttc
        else []
    )
    obs = _obs_on(r, s, vx, objects=(car, *far, *extra))
    ctx = dataclasses.replace(obs.context, dist_to_junction=100.0 - s - 1.7 if dist is None else dist)
    if light:
        ctx = dataclasses.replace(ctx, light_state=light, dist_to_stop_line=1.0)
    obs = dataclasses.replace(obs, context=ctx)
    return st, st.act(obs, STOP, None)


def test_goes_in_a_gap_that_fits_a_launch_and_only_with_the_flag():
    assert _out(2.0, 5.5)[1].action.alpha_v == 1.0 and _out(2.0, 5.5)[1].action.brake == 0.0
    assert _out(None, 5.5)[1].action == STOP  # flag off: the policy's stop stands


def test_holds_when_the_gap_is_too_short_for_a_launch():
    assert _out(2.0, 3.0)[1].action == STOP


def test_commit_is_latched_until_the_junction_is_passed():
    st, out = _out(2.0, 5.5)
    assert out.action.alpha_v == 1.0
    _, out = _out(2.0, 1.0, s=97.0, vx=1.0, stack=st)  # the next car is close now: the launch is not aborted
    assert out.action.alpha_v == 1.0
    st.reset(st.route)
    assert not st._go


def test_every_crossing_car_is_tested_at_its_own_conflict_point():
    assert (
        _out(2.0, 5.5, far_ttc=8.0)[1].action.alpha_v == 1.0
    )  # the turn's second lane (s = 108) is clear in time
    assert (
        _out(2.0, 5.5, far_ttc=5.0)[1].action == STOP
    )  # 5.0 s is too short for the 17 m launch to that point


def test_a_moving_ego_far_from_the_line_is_left_to_the_policy():
    assert _out(2.0, 9.0, s=60.0, vx=7.0)[1].action == STOP  # the test runs only while waiting at the line


def test_no_gap_acceptance_at_a_red_light():
    assert _out(2.0, 5.5, light=L.RED)[1].action == STOP


def test_no_go_with_a_lead_car_in_the_zone():
    lead = ObjectState(3, ObjectClass.CAR, 101.0, 0.0, 0.8, 0.0, 4.7, 1.9, 1.6, 0.0, 0.0)
    assert _out(2.0, 5.5, extra=(lead,))[1].action == STOP


def test_go_is_withdrawn_when_a_car_appears_while_still_before_the_line():
    st, out = _out(2.0, 5.5)
    assert out.action.alpha_v == 1.0
    _, out = _out(2.0, 1.5, s=96.2, vx=0.5, stack=st)  # creeping, still stoppable: the new car cancels the go
    assert out.action == STOP and not st._go


def test_latch_lapses_after_the_last_conflict_point_so_a_second_junction_is_retested():
    st, _ = _out(2.0, 5.5)
    assert st._go
    _, out = _out(2.0, 3.0, s=125.0, vx=2.0, stack=st, dist=8.0)  # next junction 8 m ahead, car 3 s away
    assert not st._go and out.action == STOP


def test_no_go_with_a_pedestrian_near_the_zone():
    ped = ObjectState(4, ObjectClass.PEDESTRIAN, 103.0, 1.6, 0.9, 0.0, 0.6, 0.6, 1.7, 0.0, 0.0)
    assert _out(2.0, 5.5, extra=(ped,))[1].action == STOP


def test_gap_accept_requires_the_occlusion_cap():
    with pytest.raises(ValueError):
        AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), gap_accept_a=1.45)
