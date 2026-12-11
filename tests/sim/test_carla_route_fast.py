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


def _confirm(seed):
    return carla_scenario(
        make_scenario("wet_curve", seed), "wet_curve", seed, None, ROUTES, route_set="confirm"
    )


def test_confirm_zone_start_drawn_per_seed_in_range_reproducible_end_fixed():
    z = [_confirm(s).friction_zones[0] for s in range(9960, 9970)]
    assert all(15.0 <= f.s_start <= 35.0 for f in z)
    assert len({f.s_start for f in z}) == len(z)
    assert {f.s_end for f in z} == {89.0} and {f.mu for f in z} == {0.35}
    assert _confirm(9961).friction_zones[0].s_start == z[1].s_start


def test_confirm_zone_draw_is_independent_of_entry_speed_draw():
    import numpy as np

    sc = _confirm(9960)
    assert sc.friction_zones[0].s_start == float(np.random.default_rng(9961).uniform(15, 35))
    assert sc.ego_start_speed == float(np.random.default_rng(9960).uniform(12, 14))


def test_other_routes_keep_their_fixed_zone():
    assert _fast(9930).friction_zones[0].s_start == 23.0
    sc = carla_scenario(make_scenario("wet_curve", 9930), "wet_curve", 9930, None, ROUTES, route_set="hard")
    assert sc.friction_zones[0].s_start == 23.0
