from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.cut_in import pass_rule
from hybrid_av.types import EgoState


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

    scn = make_scenario("cut_in", 3)
    p, dt, v = scn.actors[0].params, 0.05, scn.ego_start_speed
    am = ActorManager(scn, scn.route, np.random.default_rng(0))
    states = []
    for k in range(int(30.0 / dt)):  # the ego holds its speed; the trigger fires within t_cut + 0.5 s
        (o,) = am.step(k * dt, dt, EgoState(v * k * dt, 0.0, 0.0, 0.0, v, 0.0, 0.0), v * k * dt)
        states.append(((k + 1) * dt, o))
    y0 = states[0][1].y
    start = next(te for te, o in states if abs(o.y - y0) > 1e-9)
    n = 0
    for (_, a), (te, b) in pairwise(states):
        if start + dt < te < start + p["t_lc"] - 2 * dt:  # mid lane change
            n += 1
            assert np.hypot((b.x - a.x) / dt - b.vx, (b.y - a.y) / dt - b.vy) < 0.05
    assert n > 10
