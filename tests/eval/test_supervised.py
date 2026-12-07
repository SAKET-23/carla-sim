import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from hybrid_av.eval.supervised import (
    SupervisedResult,
    handover_ok,
    jerk_aware_stop_distance,
    run_supervised_episode,
)
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.safety.fallback import FallbackConfig
from hybrid_av.safety.odd import OddMonitor
from hybrid_av.safety.supervisor import Supervisor, SupervisorOutput, mrm_decel
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.faults import FaultEvent
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

SUP = yaml.safe_load(Path("configs/safety/supervisor.yaml").read_text())
ODD = yaml.safe_load(Path("configs/safety/odd.yaml").read_text())
CAM_DROP = FaultEvent("camera", "dropout", 1.0, None)


def stack():
    return AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())


def straight(v0, mu, length=1000.0):
    return Scenario(
        "mrm",
        0,
        RouteBuilder.straight(length, v0),
        None,
        (),
        mu,
        (),
        (),
        (),
        90.0,
        v0,
        0.0,
        faults=(CAM_DROP,),
    )


def episode(scn, mode="l4", reaction=None, tor_s=10.0, **kw) -> SupervisedResult:
    return run_supervised_episode(
        LiteSim(VehicleParams(), LongitudinalMap()), scn, stack(), ConstantAction(),
        Supervisor(mode, SUP, tor_s), ScriptedDriver(reaction), OddMonitor(ODD), **kw,
    )  # fmt: skip


_SUP_NONE = Path(__file__).parents[1] / "fixtures" / "sup_none_commands.json"


def _sup_none_commands():
    sim, st = LiteSim(VehicleParams(), LongitudinalMap()), stack()
    obs = sim.reset(make_scenario("nominal", 50000, {"traffic": False}))
    st.reset(sim.route())
    out = []
    for _ in range(20):
        c = st.act(obs, PolicyAction(1.0, 0.0, 0.0), sup=None).command
        out.append((c.steer, c.throttle, c.brake))
        obs, _ = sim.step(c)
    return np.array(out)


def test_sup_none_is_legacy():  # 20 command ticks from the stack before A7 (nominal 50000, no traffic)
    # OSQP: amd64 vs arm64 differ <= 1e-8 here
    assert np.allclose(_sup_none_commands(), json.loads(_SUP_NONE.read_text()), rtol=0, atol=1e-6)


def test_handover_scoring():
    assert handover_ok(0.5, 10.0, 13.9, False, 5.0)
    assert not handover_ok(1.0, 10.0, 13.9, False, 5.0)  # lateral error
    assert not handover_ok(0.5, 14.0, 13.9, False, 5.0)  # speed
    assert not handover_ok(0.5, 10.0, 13.9, True, 5.0)  # collision
    assert not handover_ok(0.5, 10.0, 13.9, False, 2.0)  # TTC


def _peak_jerk(r):  # 20-tick moving window on the measured speed, MRM part only
    tr = r.episode.trace
    i0 = 2 * next(
        i for i, o in enumerate(r.states) if o.state in ("MRM", "MRM_IMMEDIATE")
    )  # tick of the step
    a = np.diff(tr["vx"][i0:]) / 0.05
    return float(np.max(np.abs(a[20:] - a[:-20])) / (20 * 0.05))


def _stop_metrics(v0, mu):
    """(result, jerk-aware ideal). D4: the bar is 1.10 x the jerk-aware ideal. Against the original v^2/(2a) the same
    runs measured 1.05-1.60 x: THEORETICAL FAILURE of that bar (it conflicts with the jerk <= 3 bar by construction)."""
    r = episode(straight(v0, mu))
    return r, jerk_aware_stop_distance(v0, mrm_decel("in_lane_stop", mu, SUP, FallbackConfig()))


def test_in_lane_stop_distance():
    for v0 in (10, 15, 20, 25):
        r, ideal = _stop_metrics(v0, 0.8)
        assert r.states[-1].state == "STOPPED" and r.stop_distance == pytest.approx(ideal, rel=0.10), v0


MATRIX = [(v, mu) for v in (10, 15, 20, 25) for mu in (0.3, 0.8)]


@pytest.mark.parametrize("v0,mu", MATRIX)
def test_mrm_stop_matrix_litesim(v0, mu):  # E-7
    r, ideal = _stop_metrics(v0, mu)
    assert r.states[-1].state == "STOPPED"
    assert sum(r.episode.infractions[k] for k in r.episode.infractions if k.startswith("collision")) == 0
    assert r.stop_distance == pytest.approx(ideal, rel=0.10)
    assert r.peak_decel <= min(4.0, 0.7 * mu * 9.81) + 0.1
    assert _peak_jerk(r) <= 3.0
    assert _peak_combined_accel(r) <= 1.05 * mu * 9.81


def test_hazard_lights_from_mrm_start():
    r = episode(straight(15, 0.8))
    first = next(o for o in r.states if o.state in ("MRM", "MRM_IMMEDIATE"))
    assert first.hazard_lights and first.mrm_variant == "in_lane_stop"


@pytest.mark.parametrize("tor_s", [10.0, 5.0])
def test_supervised_episode_takeover_boundary(tor_s):  # E-6
    for reaction in (1.5, 3.0, 8.0, tor_s - 0.1, tor_s + 0.1, None):
        r = episode(straight(15, 0.8), "l3", reaction, tor_s)
        seq = [o.state for o in r.states]
        mrm = "MRM" in seq
        if reaction is None:
            assert seq[-1] == "STOPPED" and mrm
        elif reaction < tor_s:
            assert seq[-1] == "MANUAL" and not mrm, (tor_s, reaction)
        else:
            assert seq[-1] == "MANUAL" and mrm, (tor_s, reaction)
        assert r.handover_ok is (None if reaction is None else r.handover_ok)
        if reaction is not None:
            assert isinstance(r.handover_ok, bool)


def _pull_over(v0, mu, lim, parked=()):
    """Pull-over episode: mu below 0.3 (or a route limit above 25 m/s) leaves the ODD without a fault; shoulder = lane 0."""
    scn = dataclasses.replace(straight(lim, mu), ego_start_speed=v0, lanes=(0, 1), faults=(), actors=parked)
    st = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), planner="frenet")
    st.shoulder_lane = 0
    sup = Supervisor(
        "l4", {**SUP, "planner": "frenet"}, shoulder_fn=lambda e, p: None if e.y < -3.0 else 149.0
    )
    return run_supervised_episode(
        LiteSim(VehicleParams(), LongitudinalMap()), scn, st, ConstantAction(), sup, ScriptedDriver(None),
        OddMonitor(ODD),
    )  # fmt: skip


PULL = [
    pytest.param(15, 0.25, 15, id="15-mu0.25"),
    pytest.param(20, 0.25, 20, id="20-mu0.25"),
    pytest.param(25, 0.25, 25, id="25-mu0.25"),
    pytest.param(15, 0.8, 26, id="15-mu0.8"),
    pytest.param(20, 0.8, 26, id="20-mu0.8"),
    pytest.param(25, 0.8, 26.5, id="25-mu0.8"),
]


def _peak_combined_accel(r) -> float:
    """Largest |a| (m/s2) of the ego's world-frame path, from positions (the first 5 samples are start-up)."""
    tr = r.episode.trace
    v = np.stack([np.diff(tr["x"]), np.diff(tr["y"])]) / 0.05
    return float(np.hypot(*(np.diff(v) / 0.05))[5:].max())


@pytest.mark.parametrize("v0,mu,lim", PULL)
def test_pull_over_reaches_shoulder(v0, mu, lim):
    r = _pull_over(v0, mu, lim)
    assert "pull_over" in {o.mrm_variant for o in r.states} and r.states[-1].state == "STOPPED"
    assert r.episode.trace["y"][-1] < -2.5 and not any(
        r.episode.infractions[k] for k in r.episode.infractions
    )


def test_aeb_drops_the_pull_over():  # "unless needed": a threat in the lane makes braking win
    parked = (
        ScriptedActor(1, ObjectClass.CAR, "parked", {"s": 70.0, "lateral": 0.0, "length": 4.5, "width": 2.0}),
    )
    r = _pull_over(20, 0.25, 20, parked)
    vs = [o.mrm_variant for o in r.states]
    assert "pull_over" in vs and vs[-1] == "in_lane_stop" and vs.index("in_lane_stop") < len(vs) - 1


def test_wait_decel_never_accelerates_and_respects_comfort():
    from hybrid_av.stack import wait_decel

    req = lambda v: 10.0 + 0.0 * v
    assert wait_decel(15.0, 3.0, 3.0, req, 2.0) == 2.0  # plenty of road: comfort decel
    a = wait_decel(15.0, 3.0, 3.0, lambda v: 2.0 * v + 5.0, 2.0)
    assert (
        0.0 <= a < 2.0 and (15 - a * 3) ** 2 / 6.0 >= 2.0 * (15 - a * 3) + 5.0 - 1e-6
    )  # braked less, room kept
    assert wait_decel(10.0, 3.0, 3.0, lambda v: 1e9, 2.0) == pytest.approx(
        0.0, abs=1e-9
    )  # never enough: coast


def test_no_lane_change_in_first_3s_of_pull_over(monkeypatch):
    sim = LiteSim(VehicleParams(), LongitudinalMap())
    st = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), planner="frenet")
    obs = sim.reset(dataclasses.replace(straight(15, 0.8), lanes=(0, 1), faults=()))
    st.reset(sim.route(), (0, 1))
    st.shoulder_lane, seen, step = 0, [], st.behavior.step
    monkeypatch.setattr(
        st.behavior, "step", lambda w, t, **kw: seen.append((t, kw.get("shoulder"))) or step(w, t, **kw)
    )
    sup = SupervisorOutput("MRM", "", 0.0, 1.0, 1.0, "pull_over", True)
    for k in range(80):  # 4 s of plans (every 2nd tick), ego time = sim time
        out = st.act(obs, PolicyAction(1.0, 0.0, 0.0), sup=sup)
        obs, _ = sim.step(out.command)
    assert seen[0][0] == 0.0 and all(s is None for t, s in seen if t < 3.0)
    assert all(s == 0 for t, s in seen if t >= 3.0) and seen[-1][0] >= 3.0


def test_aeb_uses_the_wet_mu_hat(monkeypatch):
    import hybrid_av.eval.supervised as sup

    seen, real = [], sup.aeb

    def spy(objs, v, mu_hat, *a, **k):
        seen.append(mu_hat)
        return real(objs, v, mu_hat, *a, **k)

    monkeypatch.setattr(sup, "aeb", spy)
    scn = dataclasses.replace(straight(10, 0.25, 300.0), faults=())
    episode(dataclasses.replace(scn, time_limit=3.0))
    assert seen and max(seen) <= 0.6 + 1e-9, max(seen)


def test_aeb_uses_the_route_path(monkeypatch):  # D2: route centreline, delta 0, not the constant-steering arc
    import hybrid_av.eval.supervised as sup

    calls, deltas = [], []
    real_r, real_a = sup.objects_from_route, sup.aeb
    monkeypatch.setattr(sup, "objects_from_route", lambda *a, **k: calls.append(1) or real_r(*a, **k))
    monkeypatch.setattr(sup, "aeb", lambda *a, **k: deltas.append(a[5:6]) or real_a(*a, **k))
    episode(
        dataclasses.replace(
            straight(
                10,
                0.8,
                300.0,
            ),
            faults=(),
            time_limit=2.0,
        )
    )
    assert calls and all(d in ((), (0.0,)) for d in deltas)
