import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import FrictionZone, Scenario


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    u = lambda key: float(rng.uniform(*c[key]))
    mu, lead, speed, rough, radius = u("mu"), u("zone_lead"), u("start_speed"), u("roughness"), u("radius")
    arc, lim, lw = np.radians(c["angle_deg"]), c["speed_limit"], c["lane_width"]
    route = RouteBuilder.concat(
        RouteBuilder.straight(c["straight_in"], lim, lw),
        RouteBuilder.arc(radius, arc, lim, lw),
        RouteBuilder.straight(c["straight_out"], lim, lw),
    )
    zone = FrictionZone(c["straight_in"] - lead, c["straight_in"] + float(radius * arc), mu)
    return Scenario(
        "friction_drop", seed, route, None, (zone,), 1.0, (), (), (),
        float(route.length / (0.5 * lim) + c["time_slack"]), speed, rough,
    )  # fmt: skip
