import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass

LEAD_ID = 1


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    v, headway, decel, brake_t, rough = (
        float(rng.uniform(*c[k])) for k in ("speed", "headway", "decel", "brake_t", "roughness")
    )
    lead = ScriptedActor(LEAD_ID, ObjectClass.CAR, "lead", {
        "s0": headway * v, "v_cruise": v, "brake_t": brake_t, "brake_to": 0.0, "brake_decel": decel,
    })  # fmt: skip
    route = RouteBuilder.straight(c["route_length"], 13.89, c["lane_width"])
    return Scenario(
        "lead_hard_brake", seed, route, None, (), 1.0, (lead,), (), (), c["time_limit"], v, rough
    )  # fmt: skip
