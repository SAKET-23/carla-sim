import numpy as np

from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.rules import light_state
from hybrid_av.types import TrafficLightState


def test_cross_red_is_deterministic_per_seed():
    a, b, c = (make_scenario("cross_red", s) for s in (7, 7, 8))
    assert np.array_equal(a.route.x, b.route.x) and (a.actors, a.controls, a.junction_s) == (
        b.actors,
        b.controls,
        b.junction_s,
    )
    assert (a.actors, a.controls) != (c.actors, c.controls)


def test_cross_red_ego_light_is_red_when_stream_passes():
    offsets = set()
    for seed in range(40):
        sc = make_scenario("cross_red", seed)
        (light,), (stream,) = sc.controls, sc.actors
        assert light.kind == "light" and light.s == sc.junction_s[0][0]  # stop line at the junction entry
        assert stream.kind == "cross_stream" and stream.params["junction_index"] == 0
        assert all(light_state(light, t) == TrafficLightState.RED for t in np.arange(0.0, sc.time_limit, 0.5))
        offsets.add(stream.params["path_offset"])
    assert offsets <= {2.5, 3.0, 3.5, 4.0, 5.0} and len(offsets) >= 4
