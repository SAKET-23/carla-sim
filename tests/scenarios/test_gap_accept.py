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


def _out(
    a,
    ttc,
    s=96.0,
    vx=0.0,
    stack=None,
    far_ttc=None,
    extra=(),
    light=None,
    dist=None,
    clen=4.7,
    t=0.0,
    policy=None,
    with_car=True,
    width=1.9,
):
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
    car = ObjectState(1, ObjectClass.CAR, 105.0, 10.0 * ttc, 0.8, -np.pi / 2, clen, 1.9, 1.6, 0.0, -10.0)
    far = (
        [ObjectState(2, ObjectClass.CAR, 108.0, 10.0 * far_ttc, 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -10.0)]
        if far_ttc
        else []
    )
    obs = _obs_on(r, s, vx, objects=(*([car] if with_car else []), *far, *extra))
    ctx = dataclasses.replace(obs.context, dist_to_junction=100.0 - s - 1.7 if dist is None else dist)
    if light:
        ctx = dataclasses.replace(ctx, light_state=light, dist_to_stop_line=1.0)
    obs = dataclasses.replace(obs, context=ctx, ego=dataclasses.replace(obs.ego, t=t))
    return st, st.act(obs, policy or STOP, None)


def test_goes_in_a_gap_that_fits_a_launch_and_only_with_the_flag():
    assert _out(2.0, 5.5)[1].action.alpha_v == 1.0 and _out(2.0, 5.5)[1].action.brake == 0.0
    assert _out(None, 5.5)[1].action == STOP  # flag off: the policy's stop stands


def test_holds_when_the_gap_is_too_short_for_a_launch():
    assert _out(2.0, 3.0)[1].action == STOP


def test_commit_is_latched_until_the_junction_is_passed():
    st, out = _out(2.0, 5.5)
    assert out.action.alpha_v == 1.0
    _, out = _out(
        2.0, 1.0, s=98.0, vx=5.0, stack=st
    )  # a car is close now but the ego cannot stop before the entry: no abort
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
    _, out = _out(
        2.0, 1.5, s=95.4, vx=0.5, stack=st, t=1.0
    )  # creeping, still stoppable: the new car cancels the go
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


def test_margin_is_to_the_crossing_vehicles_front_not_the_egos():
    assert _out(2.0, 5.4)[1].action.alpha_v == 1.0  # a 4.7 m car
    assert _out(2.0, 5.4, clen=12.0)[1].action == STOP  # a 12 m bus's front arrives 0.36 s earlier


def test_no_go_with_a_stopped_vehicle_in_the_conflict_zone():
    stuck = ObjectState(5, ObjectClass.CAR, 104.0, 0.0, 0.8, np.pi / 2, 4.7, 1.9, 1.6, 0.0, 0.0)
    assert _out(2.0, 5.5, extra=(stuck,))[1].action == STOP


def test_hysteresis_withdraws_below_08_s_not_below_10_s_once_committed():
    st, _ = _out(2.0, 5.5)
    _, out = _out(2.0, 4.6, vx=0.4, t=1.0, stack=st)  # margin ~0.82 s: a fresh go would need 1.0
    assert out.action.alpha_v == 1.0
    _, out = _out(2.0, 4.4, vx=0.4, t=1.05, stack=st)  # margin ~0.62 s
    assert out.action == STOP and not st._go


def test_a_stopped_cross_car_with_its_nose_in_the_lane_blocks_the_go():
    nose_in = ObjectState(6, ObjectClass.CAR, 104.0, 3.15, 0.8, np.pi / 2, 4.7, 1.9, 1.6, 0.0, 0.0)
    assert (
        _out(2.0, 5.5, extra=(nose_in,))[1].action == STOP
    )  # centre 3.15 m out, nose at 0.8 m < lane half 1.75


def test_flag_off_crossing_picks_the_first_found_on_equal_ttc():
    r = RouteBuilder.straight(200.0, 11.11)
    st = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())
    st.reset(r)
    far = ObjectState(1, ObjectClass.CAR, 105.0, 50.0, 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -10.0)
    near = ObjectState(2, ObjectClass.CAR, 105.0, 25.0, 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -5.0)
    obs = _obs_on(r, 96.0, 0.0, objects=(far, near))
    st.features(obs)
    assert st.extractor._crossing(obs, 97.7)[0] == pytest.approx(
        50.0, abs=1e-6
    )  # first found, not the smaller dist


CREEP = PolicyAction(0.2, 0.0, 0.0)  # a policy that creeps instead of asking for a stop


def test_a_go_is_committed_once_the_2m_line_is_out_of_reach_even_if_a_car_appears():
    st, _ = _out(2.0, 5.5, policy=CREEP)
    _, out = _out(2.0, 1.5, s=96.4, vx=1.2, stack=st, policy=CREEP, t=1.0)  # 1.9 m out at 1.2 m/s
    assert out.action.alpha_v == 1.0 and st._go


def test_a_withdrawal_far_out_re_imposes_the_2m_line_and_the_ego_stops_there():
    st, _ = _out(2.0, 5.5, s=95.0, policy=CREEP)
    _, out = _out(2.0, 1.5, s=95.0, vx=0.5, stack=st, policy=CREEP, t=1.0)
    assert not st._go
    v, end = out.reference.v[-1], out.reference.s[-1] + 1.7
    assert end + v**2 / (2 * 2.0) < 98.3  # the reference can still brake to the 2 m line (entry 100)
    assert v < 0.5 * 2.2  # and is braking, not creeping at the policy's speed


def test_the_last_decision_before_the_go_is_committed_needs_the_full_1s_margin():
    st, _ = _out(2.0, 5.5, s=95.6)
    _, out = _out(
        2.0, 4.41, s=95.6, vx=1.0, stack=st, t=1.0
    )  # margin 0.85: the next tick is no longer stoppable
    assert out.action == STOP and not st._go
    st, _ = _out(2.0, 5.5, s=94.8)
    _, out = _out(
        2.0, 4.6, s=94.8, vx=1.0, stack=st, t=1.0
    )  # margin 0.93 with room left: hysteresis keeps it
    assert out.action.alpha_v == 1.0


def test_an_empty_junction_releases_a_held_ego():
    assert _out(2.0, 5.5, with_car=False)[1].action.alpha_v == 1.0


def test_a_stalled_ego_after_the_go_gets_the_full_launch_delay_back():
    st, _ = _out(2.0, 5.3)
    _, out = _out(2.0, 4.9, t=0.2, stack=st)  # delay counting down: 0.05 s left
    assert out.action.alpha_v == 1.0
    _, out = _out(2.0, 4.9, vx=0.1, t=0.6, stack=st)  # still not moving after the spin-up: full delay
    assert out.action == STOP


def test_a_crosswise_bus_spanning_the_lane_blocks_the_go():
    bus = ObjectState(7, ObjectClass.TRUCK, 104.0, 3.0, 1.5, np.pi / 2, 12.0, 2.5, 3.0, 0.0, 0.0)
    assert (
        _out(2.0, 5.5, extra=(bus,))[1].action == STOP
    )  # centre and corners are outside the lane, the body is not
