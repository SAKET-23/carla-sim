import itertools

import numpy as np
import pytest
from hybrid_av_nodes.mpc_core import MpcCore
from hybrid_av_nodes.tick_loop import CommandMailbox, StampMailbox

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.safety.fallback import FallbackConfig, controlled_stop
from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import (
    Control,
    EgoState,
    Observation,
    PolicyAction,
    TrafficContext,
    TrafficLightState,
)
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def obs(t, x):
    ctx = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 13.89, 3.5, 0.0, 0.1)
    return Observation(
        EgoState(t=t, x=x, y=0, psi=0, vx=10, vy=0, r=0), (), ctx, float("nan"), "ground_truth"
    )


def stack():
    return AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())


def core():
    c = MpcCore(stack())
    c.on_route(RouteBuilder.straight(300.0, 13.89))
    return c


def test_policy_ticks():
    c = core()
    assert [c.needs_action(k) for k in range(5)] == [True, False, True, False, True]


def test_matches_direct_stack_calls():
    c, s = core(), stack()
    s.reset(RouteBuilder.straight(300.0, 13.89))
    a = PolicyAction(1.0, 0.0, 0.0)
    for k in range(5):
        o = obs(k * 0.05, 10 + 0.5 * k)
        f1 = c.features(o)
        out1 = c.act(o, a, f1)
        out2 = s.act(o, a, s.features(o))
        assert out1.command == out2.command


def test_stamp_mailbox_generic_and_alias():
    assert CommandMailbox is StampMailbox
    mb = StampMailbox()
    mb.put(1.0, PolicyAction(1.0, 0.0, 0.0))
    assert mb.wait_for(1.0, 0.01) == PolicyAction(1.0, 0.0, 0.0) and mb.wait_for(2.0, 0.01) is None


def sup_core(supervisor):
    c = MpcCore(stack(), supervisor=supervisor)
    c.on_route(RouteBuilder.straight(300.0, 13.89))
    return c


def run(c, k):
    o = obs(k * 0.05, 10.0)
    return c.act(o, PolicyAction(1.0, 0.0, 0.0), c.features(o), tick=k), o


def test_supervisor_in_lane_stop_forces_controlled_stop():
    for state in ("MRM", "MRM_IMMEDIATE"):
        c = sup_core("l3")
        c.on_supervisor(SupervisorOutput(state, "", 0.0, 1.0, 1.0, "in_lane_stop", True), 0)
        out, o = run(c, 0)
        assert (
            out.control.ax
            == controlled_stop(
                o.ego,
                c.stack.route,
                Control(0.0, 0.0),
                out.features.mu_est,
                FallbackConfig(),
                c.stack.params,
            ).ax
        )  # first step: one jerk increment below zero
        assert out.control.ax < 0


def test_supervisor_silent_3_periods_forces_controlled_stop():
    c = sup_core("l3")
    c.on_supervisor(SupervisorOutput("NOMINAL", "", 0.0, 1.0, 1.0, "", False), 0)
    ax = [run(c, k)[0].control.ax for k in range(6)]  # ticks 0-5: up to 5 ticks of silence, nominal
    assert all(b != pytest.approx(a - 0.15) for a, b in itertools.pairwise(ax))  # no jerk-limited ramp yet
    ax6 = run(c, 6)[0].control.ax  # 6 ticks = 3 periods: the controlled stop, one jerk step per tick
    assert ax6 == pytest.approx(ax[-1] - 0.15)
    assert run(c, 7)[0].control.ax == pytest.approx(ax6 - 0.15)


def test_supervisor_off_ignores_silence():
    c = sup_core("off")
    assert min(run(c, k)[0].control.ax for k in range(12)) > -0.5
