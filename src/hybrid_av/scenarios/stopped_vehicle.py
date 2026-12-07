import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.scenarios import adjacent_lane
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.types import ObjectClass

RETURN_DIST = 40.0  # m past the car centre by which the ego must be back at its lane centre
RETURN_TOL = 0.3  # m, "at lane centre"


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    lim, lw = float(rng.choice(c["speed_limits"])), c["lane_width"]
    s, rough = float(rng.uniform(*c["car_s"])), float(rng.uniform(*c["roughness"]))
    adj = adjacent_lane(c, rng)  # drawn last: the other values keep their seeds
    route = RouteBuilder.straight(c["route_length"], lim, lw)
    box = {"length": c["car_length"], "width": c["car_width"]}
    actors = [ScriptedActor(1, ObjectClass.CAR, "parked", {"s": s, "lateral": 0.0, **box})]
    if (
        adj == "blocked"
    ):  # shortcut: the blocker is stationary (P2-E4 says IDM); upgrade when a slow IDM car is wanted
        actors.append(ScriptedActor(2, ObjectClass.CAR, "parked", {"s": s, "lateral": lw, **box}))
    return Scenario(
        "stopped_vehicle", seed, route, None, (), 1.0, tuple(actors), (), (), c["time_limit"],
        c["start_speed_frac"] * lim, rough, (1, 0),
    )  # fmt: skip


def outcome(scn: Scenario, trace: dict) -> dict:
    """Metrics of one episode: clearance (m, edge to edge, while alongside the car), stop gap, max |y|, distance from the car centre to the first point past it with |y| < RETURN_TOL.

    The route is straight along +x from the origin, so x is the route s and y the lateral offset.
    """
    car = scn.actors[0].params
    x, y, (el, ew, off) = trace["x"], trace["y"], trace["ego_box"]
    alongside = np.abs(x + off - car["s"]) < (el + car["length"]) / 2
    clear = float(np.abs(y[alongside]).min() - (ew + car["width"]) / 2) if alongside.any() else np.inf
    past = x + off > car["s"] + car["length"] / 2  # ego CG beyond the car's front edge
    back = past & (np.abs(y) < RETURN_TOL)
    return {
        "clearance": clear,
        "stop_gap": float(car["s"] - car["length"] / 2 - (x[-1] + off + el / 2)),
        "max_lateral": float(np.abs(y).max()),
        "return_dist": float(x[back][0] - car["s"]) if back.any() else np.inf,
    }


def pass_rule(res, scn: Scenario) -> bool:
    """Free lane: no collision, clearance >= 1 m, back in lane within 40 m. Blocked: no collision, stopped >= 3 m behind, |y| < 0.2 m."""
    o, hit = outcome(scn, res.trace), sum(v for k, v in res.infractions.items() if k.startswith("collision"))
    if len(scn.actors) == 1:
        return hit == 0 and o["clearance"] >= 1.0 and o["return_dist"] <= RETURN_DIST
    return hit == 0 and o["stop_gap"] >= 3.0 and o["max_lateral"] < 0.2
