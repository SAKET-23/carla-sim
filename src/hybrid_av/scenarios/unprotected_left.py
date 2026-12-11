import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = c["speed_limit"], c["lane_width"]
    route = RouteBuilder.concat(
        RouteBuilder.straight(c["straight_in"], lim, lw),
        RouteBuilder.arc(c["radius"], np.radians(c["angle_deg"]), lim, lw),
        RouteBuilder.straight(c["straight_out"], lim, lw),
    )
    stream = ScriptedActor(1, ObjectClass.CAR, "cross_stream", {
        "junction_index": 0, "direction": 0, "speed": float(rng.uniform(*c["cross_speed"])),
        "gap_mean": float(rng.uniform(*c["gap_mean"])), "gap_min": c["gap_min"], "path_offset": c["cross_path_offset"],
    })  # fmt: skip
    rough = float(rng.uniform(*c["roughness"]))
    if c["hole_t"]:  # drawn last: the other draws of a seed do not move
        stream.params["hole"] = (float(rng.uniform(*c["hole_t"])), float(rng.uniform(*c["hole_w"])))
    return Scenario(
        "unprotected_left", seed, route, None, (), 1.0, (stream,), (), (tuple(c["junction"]),),
        c["time_limit"], c["start_speed"], rough,
    )  # fmt: skip


def pass_rule(res) -> bool:
    """No collision and the turn is completed within the time limit."""
    hit = sum(v for k, v in res.infractions.items() if k.startswith("collision"))
    return hit == 0 and res.route_completion >= 1.0
