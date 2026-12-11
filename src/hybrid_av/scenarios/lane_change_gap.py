import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    lead_gap, gap = float(rng.uniform(*c["lead_gap"])), float(rng.uniform(*c["follower_gap"]))
    rel, rough = float(rng.uniform(*c["follower_rel_speed"])), float(rng.uniform(*c["roughness"]))
    v0 = c["start_speed"]
    idm = lambda i, s0, v, lane: ScriptedActor(
        i, ObjectClass.CAR, "idm_vehicle", {"s0": s0, "v0": v, "lane": float(lane), "length": c["car_length"]}
    )
    actors = (idm(1, lead_gap, c["lead_v0"], 0), idm(2, -gap, max(v0 + rel, 1.0), 1))
    if c["stream_v"]:  # drawn after the draws above: they do not move
        hw, hole, ahead, v = (
            float(rng.uniform(*c[k])) for k in ("stream_headway", "stream_hole", "stream_ahead", "stream_v")
        )
        n = range(c["stream_n"])
        target = [idm(10 + k, ahead + k * hw, v, 1) for k in n] + [
            idm(20 + k, ahead - hole - k * hw, v, 1) for k in n
        ]
        right = rng.uniform(-hw, 0.0)
        actors = (
            actors[0],
            *target,
            *(idm(30 + k, right + k * hw, v - 2.0, -1) for k in range(-c["stream_n"], c["stream_n"])),
        )
    return Scenario(
        "lane_change_gap", seed, RouteBuilder.straight(c["route_length"], lim, lw), None, (), 1.0, actors, (), (),
        c["time_limit"], v0, rough, (1, 1),
    )  # fmt: skip


def pass_rule(res) -> bool:
    """No collision with the lead or the follower."""
    return sum(v for k, v in res.infractions.items() if k.startswith("collision")) == 0
