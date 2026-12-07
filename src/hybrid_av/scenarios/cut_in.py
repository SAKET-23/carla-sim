import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.triggers import ScriptStep, Trigger
from hybrid_av.types import ObjectClass

_EGO_CAR_LEN = 4.7  # m, only to place the cutter: gap is bumper to bumper at the lane-change start
_NEVER = 1e9  # s, t_cut of a cutter whose lane change is started by its script step


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    t_cut, side = float(rng.uniform(*c["t_cut"])), int(rng.choice(c["side"]))
    rough = float(rng.uniform(*c["roughness"]))
    while True:  # TTC and gap drawn independently; keep pairs whose closing speed is inside rel_speed
        gap, ttc = float(rng.uniform(*c["gap"])), float(rng.uniform(*c["ttc"]))
        if gap / ttc <= -c["rel_speed"][0]:
            break
    v0 = c["start_speed_frac"] * lim
    v = v0 - gap / ttc
    d = _EGO_CAR_LEN / 2 + 2.25 + gap  # centre distance at the cut-in
    # s0: the trigger fires t_cut s after the start if the ego holds v0 (the stack may slow: then it fires later)
    cutter = ScriptedActor(
        1, ObjectClass.CAR, "cut_in",
        {"s0": d + (v0 - v) * t_cut, "v": v, "lane": float(side), "t_cut": _NEVER, "t_lc": c["t_lc"]},
        (ScriptStep(Trigger("ego_dist", d, 1), "cut_in", {}),),
    )  # fmt: skip
    return Scenario(
        "cut_in", seed, RouteBuilder.straight(c["route_length"], lim, lw), None, (), 1.0, (cutter,), (), (),
        c["time_limit"], v0, rough, (int(side > 0), int(side < 0)),
    )  # fmt: skip


def pass_rule(res) -> bool:
    """No collision (at-fault attribution is K-3's rule; any collision counts here)."""
    return sum(v for k, v in res.infractions.items() if k.startswith("collision")) == 0
