"""merge_deadlock seed 9901 in CARLA: the stack launched into a 2.45 s gap because the junction entry came from the
map's is_junction flags (~10 m past the crossing) instead of the scenario's, where the cross stream is placed."""

import dataclasses

import numpy as np

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.carla_backend.scenario_setup import junction_entries
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, ObjectState, PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.test_stack import _obs_on

LANE_S, T_ARR, FRONT = 82.2, 2.5, 1.7
NOSE_LIMIT = LANE_S - 0.95  # near edge of the southbound car


def _entry(use_scenario):
    wp_s = np.arange(0.0, 108.0, 1.0)
    in_junction = (
        wp_s >= 91.8
    ).tolist()  # CARLA reported the entry at bumper s 91.8, the stream crosses at ~82
    return junction_entries(((78.0, 98.8),) if use_scenario else (), in_junction, wp_s)[0]


def _run(entry):
    r = RouteBuilder.straight(200.0, 8.33)
    st = AutonomyStack(
        VehicleParams(),
        LongitudinalMap(),
        MPCConfig(obstacle_rows="spec", creep_linearize=True),
        ReferenceConfig(),
        junction_yield=True,
        occlusion_cap=True,
        gap_accept_a=1.45,
    )
    st.reset(r)
    s, v, thr_while_waiting, nose = 74.2, 0.0, 0.0, 0.0
    act = PolicyAction(0.61, 0.0, 0.0)  # the recorded policy output at tick 282
    for k in range(60):
        t = k * 0.05
        car = ObjectState(
            1, ObjectClass.CAR, LANE_S, 10.0 * (T_ARR - t), 0.8, -np.pi / 2, 4.7, 1.9, 1.6, 0.0, -10.0
        )
        obs = _obs_on(r, s, v, objects=(car,))
        ctx = dataclasses.replace(obs.context, dist_to_junction=entry - (s + FRONT))
        obs = dataclasses.replace(obs, context=ctx, ego=dataclasses.replace(obs.ego, t=t))
        out = st.act(obs, act, None)
        if T_ARR - t > 0.5:
            thr_while_waiting = max(thr_while_waiting, out.command.throttle)
        ax = float(out.control.ax)
        v = max(v + ax * 0.05, 0.0)
        s += v * 0.05
        nose = max(nose, s + FRONT)
    return thr_while_waiting, nose


def test_carla_launch_into_a_short_gap_is_refused():
    thr, nose = _run(_entry(True))
    assert thr == 0.0 and nose < NOSE_LIMIT


def test_scenario_entry_replaces_the_map_entry_only_when_the_scenario_has_one():
    assert _entry(True) == 78.0
    assert _entry(False) == 92.0  # no scenario junction: the first map is_junction waypoint
