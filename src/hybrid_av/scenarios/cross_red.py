import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor, TrafficControl
from hybrid_av.types import ObjectClass

_ALWAYS_RED = (0.0, 0.0, 1e4)  # green, yellow, red: red for the whole episode


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim = float(rng.choice(c["speed_limits"]))
    route = RouteBuilder.straight(c["route_length"], lim, c["lane_width"])
    entry = float(rng.uniform(*c["junction_s"]))
    offset = float(rng.choice(c["cross_path_offsets"]))
    speed, direction = float(rng.uniform(*c["cross_speed"])), float(rng.choice([-1.0, 1.0]))
    rough = float(rng.uniform(*c["roughness"]))
    stream = ScriptedActor(1, ObjectClass.CAR, "cross_stream", {
        "junction_index": 0, "direction": direction, "speed": speed,
        "gap_mean": c["cross_gap_mean"], "gap_min": c["cross_gap_min"], "path_offset": offset,
    })  # fmt: skip
    return Scenario(
        "cross_red", seed, route, None, (), 1.0, (stream,), (TrafficControl("light", entry, _ALWAYS_RED),),
        ((entry, entry + c["junction_length"]),), c["time_limit"], c["start_speed_frac"] * lim, rough,
    )  # fmt: skip
