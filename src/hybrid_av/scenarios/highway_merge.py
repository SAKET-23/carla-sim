import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass

_BARRIER_ID = 1


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    u = lambda key: float(rng.uniform(*c[key]))
    lw, v0 = c["lane_width"], c["start_speed"]
    end, rough, hw, diff = u("ramp_end_s"), u("roughness"), u("headway"), u("speed_diff")
    barrier = ScriptedActor(
        _BARRIER_ID, ObjectClass.UNKNOWN, "static_obstacle",
        {"s": end, "lateral": 0.0, "length": 1.0, "width": lw * 0.9},
    )  # fmt: skip
    traffic = tuple(
        ScriptedActor(
            2 + k, ObjectClass.CAR, "idm_vehicle",
            {"s0": (k + 0.5) * hw, "v0": v0 + diff, "lane": 1.0, "length": c["car_length"]},
        )
        for k in range(c["n_traffic"])
    )  # fmt: skip
    return Scenario(
        "highway_merge", seed, RouteBuilder.straight(c["route_length"], c["speed_limits"][0], lw), None, (), 1.0,
        (barrier, *traffic), (), (), c["time_limit"], v0, rough, (1, 0),
    )  # fmt: skip
