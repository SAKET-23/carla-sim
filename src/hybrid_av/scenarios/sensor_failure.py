import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario
from hybrid_av.sim.faults import FaultEvent


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    target, kind = c["pairs"][int(rng.integers(len(c["pairs"])))]
    t0, dur, rough = (float(rng.uniform(*c[k])) for k in ("t_start", "duration", "roughness"))
    route = RouteBuilder.straight(c["route_length"], c["speed_limit"], c["lane_width"])
    return Scenario(
        "sensor_failure", seed, route, None, (), 1.0, (), (), (), c["time_limit"], c["start_speed"], rough,
        faults=(FaultEvent(target, kind, t0, dur),),
    )  # fmt: skip
