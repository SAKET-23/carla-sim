import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass

_EGO_CAR_LEN = 4.7  # m, only to place the cutter: gap is bumper to bumper at the lane-change start


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    gap, rel = float(rng.uniform(*c["gap"])), float(rng.uniform(*c["rel_speed"]))
    t_cut, side = float(rng.uniform(*c["t_cut"])), int(rng.choice(c["side"]))
    rough = float(rng.uniform(*c["roughness"]))
    v0 = c["start_speed_frac"] * lim
    v = v0 + rel
    # at t_cut the gap is `gap` if the ego holds v0 (the stack may slow down: then the real TTC is longer)
    s0 = (_EGO_CAR_LEN + 4.5) / 2 + gap + v0 * t_cut - v * t_cut
    cutter = ScriptedActor(1, ObjectClass.CAR, "cut_in", {
        "s0": s0, "v": v, "lane": float(side), "t_cut": t_cut, "t_lc": c["t_lc"],
    })  # fmt: skip
    return Scenario(
        "cut_in", seed, RouteBuilder.straight(c["route_length"], lim, lw), None, (), 1.0, (cutter,), (), (),
        c["time_limit"], v0, rough, (int(side > 0), int(side < 0)),
    )  # fmt: skip


def pass_rule(res) -> bool:
    """No collision (at-fault attribution is K-3's rule; any collision counts here)."""
    return sum(v for k, v in res.infractions.items() if k.startswith("collision")) == 0
