from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.cut_in import pass_rule


def _same(a, b):
    return np.array_equal(a.route.x, b.route.x) and (a.actors, a.controls, a.lanes, a.ego_start_speed) == (
        b.actors,
        b.controls,
        b.lanes,
        b.ego_start_speed,
    )


def test_cut_in_is_deterministic_per_seed():
    assert _same(make_scenario("cut_in", 7), make_scenario("cut_in", 7))
    assert not _same(make_scenario("cut_in", 7), make_scenario("cut_in", 8))


def test_cut_in_pass_rule_detects_collision():
    ok = SimpleNamespace(infractions={"collision_vehicle": 0}, route_completion=1.0)
    assert pass_rule(ok) and not pass_rule(
        SimpleNamespace(infractions={"collision_vehicle": 1}, route_completion=1.0)
    )


def test_cut_in_reports_lateral_velocity_during_the_lane_change():
    from hybrid_av.sim.litesim.actors import ActorManager
    from hybrid_av.types import EgoState

    scn = make_scenario("cut_in", 3)
    p, dt, ego = scn.actors[0].params, 0.05, EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    am = ActorManager(scn, scn.route, np.random.default_rng(0))
    t = 0.0
    states = []
    while t < p["t_cut"] + p["t_lc"] + 0.5:
        (o,) = am.step(t, dt, ego, 0.0)
        states.append((t + dt, o))
        t += dt
    n = 0
    for (_, a), (te, b) in pairwise(states):
        if p["t_cut"] + dt < te < p["t_cut"] + p["t_lc"]:  # mid lane change
            n += 1
            assert np.hypot((b.x - a.x) / dt - b.vx, (b.y - a.y) / dt - b.vy) < 0.05
    assert n > 10
