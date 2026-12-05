from types import SimpleNamespace

import numpy as np

from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.stopped_vehicle import pass_rule


def _same(a, b):
    return np.array_equal(a.route.x, b.route.x) and (a.actors, a.controls, a.lanes, a.ego_start_speed) == (
        b.actors,
        b.controls,
        b.lanes,
        b.ego_start_speed,
    )


def test_stopped_vehicle_is_deterministic_per_seed():
    assert _same(make_scenario("stopped_vehicle", 7), make_scenario("stopped_vehicle", 7))
    assert not _same(make_scenario("stopped_vehicle", 7), make_scenario("stopped_vehicle", 8))


def test_stopped_vehicle_pass_rule_detects_collision():
    from hybrid_av.scenarios.stopped_vehicle import outcome

    scn = make_scenario("stopped_vehicle", 3, {"adjacent_lane": "free"})
    car = scn.actors[0].params["s"]
    trace = {"x": np.array([car - 20.0, car - 12.0]), "y": np.zeros(2), "ego_box": np.array([4.7, 1.9, 1.4])}
    ok = SimpleNamespace(infractions={"collision_vehicle": 0}, trace=trace)
    bad = SimpleNamespace(infractions={"collision_vehicle": 1}, trace=trace)
    blocked = make_scenario("stopped_vehicle", 3, {"adjacent_lane": "blocked"})
    assert len(blocked.actors) == 2 and outcome(scn, trace)["stop_gap"] > 3.0
    assert pass_rule(ok, blocked) and not pass_rule(bad, blocked)
    assert not pass_rule(ok, scn)  # free lane: never passed the car
