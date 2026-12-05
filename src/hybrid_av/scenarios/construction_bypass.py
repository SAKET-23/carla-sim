import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.scenarios import adjacent_lane
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    first, closure, rough = (float(rng.uniform(*c[k])) for k in ("first_cone_s", "closure", "roughness"))
    adj = adjacent_lane(c, rng)
    n, size, v0 = round(closure / c["cone_spacing"]) + 1, c["cone_size"], c["start_speed_frac"] * lim
    cones = [
        ScriptedActor(
            1 + k, ObjectClass.UNKNOWN, "static_obstacle",
            {"s": first + k * c["cone_spacing"], "lateral": 0.0, "length": size, "width": size},
        )
        for k in range(n)
    ]  # fmt: skip
    lanes, other = (1, 0), []
    if adj == "busy":  # a slow platoon placed to be alongside the first cone when the ego gets there
        v_t = c["busy_speed_frac"] * lim
        s0 = first - v_t * first / v0
        other = [
            ScriptedActor(
                100 + k, ObjectClass.CAR, "idm_vehicle",
                {"s0": s0 + (k - c["n_busy"] / 2) * c["busy_headway"], "v0": v_t, "lane": 1.0, "length": 4.5},
            )
            for k in range(c["n_busy"])
        ]  # fmt: skip
    elif adj == "oncoming":
        lanes = (0, 0)
        other = [ScriptedActor(
            100, ObjectClass.CAR, "oncoming_stream",
            {"s": c["route_length"], "lateral": lw, "speed": lim, "gap_mean": c["oncoming_gap_mean"], "gap_min": c["oncoming_gap_min"]},
        )]  # fmt: skip
    return Scenario(
        "construction_bypass", seed, RouteBuilder.straight(c["route_length"], lim, lw), None, (), 1.0,
        (*cones, *other), (), (), c["time_limit"], v0, rough, lanes,
    )  # fmt: skip
