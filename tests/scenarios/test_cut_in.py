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
