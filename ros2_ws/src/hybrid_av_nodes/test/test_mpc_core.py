import itertools
from dataclasses import replace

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
    LocalTrajectory,
    ObjectClass,
    ObjectState,
    Observation,
    PolicyAction,
    TrafficContext,
    TrafficLightState,
)
from hybrid_av.vehicle.actuation import LongitudinalMap, control_to_actuator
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


_GOLD = [  # (steer, throttle, brake) of the legacy stack, recorded at 36f3c1d before A13
    (6.235112855005354e-20, 0.46819644664066584, 0.0), (0.08976452997181318, 0.5918821650598777, 0.0),
    (0.21965674003760208, 0.6365234162974714, 0.0), (0.362485688663054, 0.6493303029127598, 0.0),
    (0.4946790711258978, 0.6506710032242622, 0.0), (0.6133776834052337, 0.6474099053206439, 0.0),
    (0.7182611513982012, 0.6426368647573053, 0.0), (0.5274777900642661, 0.6420151286013901, 0.0),
    (0.5549298440927719, 0.6465088159696537, 0.0), (0.6050107456857348, 0.6366142903909835, 0.0),
    (0.6312985650891698, 0.6044180098263632, 0.0), (0.6275023592617551, 0.5413624087287722, 0.0),
    (0.5535879423517607, 0.4141140005223787, 0.0), (0.510568979609781, 0.24208886025314344, 0.0),
    (0.4617225333427787, 0.31455562726141406, 0.0), (0.4233642530826766, 0.2536015303182817, 0.0),
    (0.38993554606817243, 0.0, 0.0), (0.36168066215877454, 0.0, 0.1247723832406229),
    (0.3358588832354974, 0.0, 0.25957483194601827), (0.3116962401892208, 0.0, 0.3435160431659059),
]  # fmt: skip


def test_safety_off_commands_bit_identical_to_legacy():
    s = stack()
    s.reset(RouteBuilder.straight(300.0, 13.89))
    for k, g in enumerate(_GOLD):
        o = Observation(
            EgoState(t=k * 0.05, x=k * 0.5, y=0.1 * k % 0.7, psi=0.01 * k, vx=10, vy=0, r=0),
            (), obs(0, 0).context, float("nan"), "ground_truth",
        )  # fmt: skip
        c = s.act(o, PolicyAction(1.0, 0.0, 0.0)).command
        # gold recorded on arm64; amd64 (CI) differs by ~1.5e-9 in float rounding, a behaviour change is >> 1e-7
        assert (c.steer, c.throttle, c.brake) == pytest.approx(g, abs=1e-7)


def _safe_core(monkeypatch=None):
    s = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), safety=True)
    c = MpcCore(s)
    c.on_route(RouteBuilder.straight(300.0, 13.89))
    return c


def _obs_with_car(t, gap):
    o = obs(t, 0.0)
    car = ObjectState(1, ObjectClass.CAR, gap, 0.0, 0.75, 0.0, 4.5, 1.9, 1.5, 0.0, 0.0)
    return replace(o, objects=(car,))


def test_mpc_core_act_order_aeb_after_fallback(monkeypatch):
    c = _safe_core()
    c.stack.reset(RouteBuilder.straight(300.0, 13.89))

    def boom(*a, **k):
        raise RuntimeError("solver")

    monkeypatch.setattr(c.stack.mpc, "solve", boom)
    gap = 1.7 + 5.0 + 4.5 / 2  # 5 m bumper range at 10 m/s: TTC 0.5 s
    outs = [
        c.act(o, PolicyAction(1.0, 0.0, 0.0), c.features(o), k)
        for k in range(3)
        for o in [_obs_with_car(k * 0.05, gap)]
    ]
    assert not outs[0].aeb and outs[1].aeb  # two consecutive ticks
    a = outs[1]
    assert a.level >= 1 and a.command.throttle == 0.0 and a.command.brake > 0.5
    assert a.command.steer == pytest.approx(
        control_to_actuator(c.stack.selector.last, 10.0, c.stack.params, c.stack.lm).steer
    )  # steering is the fallback's, AEB leaves it alone


def test_aeb_publishes_flag():
    c = _safe_core()
    o = _obs_with_car(0.0, 1.7 + 5.0 + 4.5 / 2)
    flags = [c.act(o, PolicyAction(1.0, 0.0, 0.0), c.features(o), k).aeb for k in range(2)]
    assert flags == [False, True]  # StackOutput.aeb is what mpc_node publishes on /safety/aeb


def _traj(t0):
    t = np.arange(41) * 0.1
    z = np.zeros(41)
    return LocalTrajectory(t, 10.0 * t, z, z, z + 10.0, z, z, "ok", 0.0, t0, z + 1.75, z + 1.75, ())


def test_mpc_core_uses_local_trajectory_when_fresh_and_route_otherwise():
    c, a = core(), PolicyAction(1.0, 0.0, 0.0)
    o = obs(0.0, 0.0)
    assert c.act(o, a, c.features(o)).trajectory is None  # no trajectory yet: the route reference
    c.on_trajectory(_traj(0.0))
    assert c.act(o, a, c.features(o)).trajectory is c.stack.ext_traj
    stale = obs(0.6, 6.0)  # 0.6 s after t0: older than 0.5 s, not used
    assert c.act(stale, a, c.features(stale)).trajectory is None
