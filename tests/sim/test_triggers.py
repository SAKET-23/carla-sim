import numpy as np
import yaml

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.scenarios import dump_concrete
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.triggers import ScriptStep, Trigger, fired
from hybrid_av.types import ObjectClass


def first_fire(trig, v, conflict_s, dt):
    for k in range(10000):
        t = k * dt
        if fired(trig, t, v * t, v, {trig.actor_id: conflict_s}):
            return t
    raise AssertionError("never fired")


def test_trigger_ego_ttc_exact_at_varying_speed():
    for v in (5.6, 8.3, 13.9):  # 20, 30, 50 km/h
        t_star = (100.0 - 2.0 * v) / v  # ttc < 2.0 first holds when ego_s > 100 - 2 v
        t_fire = first_fire(Trigger("ego_ttc", 2.0, 7), v, conflict_s=100.0, dt=0.05)
        assert abs(t_fire - t_star) <= 0.05


def test_fired_boundaries():
    none: dict[int, float] = {}
    assert not fired(Trigger("time", 1.0), 0.99, 0, 0, none) and fired(Trigger("time", 1.0), 1.0, 0, 0, none)
    assert not fired(Trigger("ego_s", 10.0), 0, 9.99, 0, none) and fired(
        Trigger("ego_s", 10.0), 0, 10.0, 0, none
    )
    d = Trigger("ego_dist", 10.0, 3)
    assert fired(d, 0, 10.0, 0, {3: 20.0}) and not fired(d, 0, 9.99, 0, {3: 20.0})  # gap <= value
    q = Trigger("ego_ttc", 2.0, 3)
    assert not fired(q, 0, 0.0, 10.0, {3: 20.0}) and fired(q, 0, 0.0, 10.01, {3: 20.0})  # strictly <
    assert fired(q, 0, 0.0, 0.0, {3: 0.19}) and not fired(
        q, 0, 0.0, 0.0, {3: 0.5}
    )  # v = 0 uses the 0.1 floor


def _scripted(seed: int) -> Scenario:
    rng = np.random.default_rng(seed)  # stands in for a family builder: values drawn from the seed only
    step = ScriptStep(
        Trigger("ego_ttc", float(rng.uniform(1, 3)), 3), "walk", {"speed": float(rng.uniform(1, 3))}
    )
    ped = ScriptedActor(3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 80.0, "side": 1.0}, (step,))
    return Scenario("t", seed, RouteBuilder.straight(200, 10), None, (), 1.0, (ped,), (), (), 60.0, 8.0)


def test_script_deterministic_by_seed():
    a, b, c = _scripted(5), _scripted(5), _scripted(6)
    assert a.actors == b.actors and a.actors != c.actors
    assert dump_concrete(a) == dump_concrete(b) != dump_concrete(c)
    assert yaml.safe_load(dump_concrete(a))["actors"][0]["script"][0]["when"]["kind"] == "ego_ttc"
