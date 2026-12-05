import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.triggers import ScriptStep, Trigger
from hybrid_av.types import ObjectClass

_PED_ID = 3


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    u = lambda key: float(rng.uniform(*c[key]))
    v, ttc, walk = u("ego_speed_kmh") / 3.6, u("ttc_trig"), u("walk_speed")
    d1, d2 = u("parked_before"), u("parked_before")
    height, side = float(rng.choice(c["ped_height"])), float(rng.choice([-1.0, 1.0]))
    rough = u("roughness")
    lw, s_c = c["lane_width"], c["crossing_s"]
    # one car on each side, so the pedestrian is hidden whichever side it waits on
    box = {"length": 4.5, "width": 1.9, "lateral": lw / 2 + 1.0}
    cars = (
        ScriptedActor(1, ObjectClass.CAR, "parked", {"s": s_c - d1, **box}),
        ScriptedActor(2, ObjectClass.CAR, "parked", {"s": s_c - d2, **box, "lateral": -box["lateral"]}),
    )
    ped = ScriptedActor(
        _PED_ID, ObjectClass.PEDESTRIAN, "pedestrian_crossing",
        {"s": s_c, "speed": walk, "side": side, "height": height},
        (ScriptStep(Trigger("ego_ttc", ttc, _PED_ID), "walk", {"speed": walk}),),
    )  # fmt: skip
    return Scenario(
        "occluded_pedestrian", seed, RouteBuilder.straight(c["route_length"], 13.89, lw), None, (), 1.0,
        (*cars, ped), (), (), c["time_limit"], v, rough,
    )  # fmt: skip
