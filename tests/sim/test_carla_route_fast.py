"""wet_curve_fast (A4 in CARLA): LiteSim's speed limit, entry speed drawn per seed, the hard variant's time limit kept."""

from pathlib import Path

from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.carla_backend.routes import carla_scenario

ROUTES = Path(__file__).resolve().parents[2] / "configs/scenarios/carla_routes.yaml"


def _fast(seed):
    return carla_scenario(make_scenario("wet_curve", seed), "wet_curve", seed, None, ROUTES, route_set="fast")


def test_fast_route_uses_litesim_speed_limit_and_keeps_the_time_limit_speed():
    rc = _fast(9930).carla_route
    assert rc["cache"]["speed_limit"] == 13.89
    assert rc["time_limit_speed"] == 30.0 / 3.6


def test_entry_speed_is_drawn_per_seed_in_range_and_reproducible():
    v = [_fast(s).ego_start_speed for s in range(9930, 9940)]
    assert all(12.0 <= x <= 14.0 for x in v)
    assert len(set(v)) == len(v)
    assert _fast(9931).ego_start_speed == v[1]


def test_hard_variant_unchanged():
    sc = carla_scenario(make_scenario("wet_curve", 9930), "wet_curve", 9930, None, ROUTES, route_set="hard")
    assert sc.ego_start_speed == 13.0 and "cache" not in sc.carla_route
