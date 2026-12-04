import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    first, closure, rough = (float(rng.uniform(*c[k])) for k in ("first_cone_s", "closure", "roughness"))
    n, size = round(closure / c["cone_spacing"]) + 1, c["cone_size"]
    # shortcut: the adjacent lane is always blocked (second cone row); upgrade with A4's adjacent_lane
    cones = [
        ScriptedActor(
            1 + 2 * k + row, ObjectClass.UNKNOWN, "static_obstacle",
            {"s": first + k * c["cone_spacing"], "lateral": row * lw, "length": size, "width": size},
        )
        for k in range(n) for row in (0, 1)
    ]  # fmt: skip
    return Scenario(
        "construction_bypass", seed, RouteBuilder.straight(c["route_length"], lim, lw), None, (), 1.0,
        tuple(cones), (), (), c["time_limit"], c["start_speed_frac"] * lim, rough, (1, 0),
    )  # fmt: skip
