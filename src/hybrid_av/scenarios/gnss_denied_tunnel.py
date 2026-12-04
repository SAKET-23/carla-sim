import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario
from hybrid_av.sim.faults import FaultEvent


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    start, dropout, rough = (float(rng.uniform(*c[k])) for k in ("start_s", "dropout_m", "roughness"))
    v = c["speed"]
    route = RouteBuilder.straight(start + dropout + c["margin"], v, c["lane_width"])
    return Scenario(
        "gnss_denied_tunnel", seed, route, None, (), 1.0, (), (), (), float(route.length / (0.5 * v) + c["time_slack"]),
        v, rough, faults=(FaultEvent("gnss", "dropout", start / v, dropout / v),),
    )  # fmt: skip
