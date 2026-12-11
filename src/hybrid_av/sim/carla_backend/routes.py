"""CARLA start/goal lookup shared by scripts/run_scenario.py and the bridge node (no `carla` import)."""

import dataclasses
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.sim.base import FrictionZone


def carla_scenario(
    sc,
    family: str,
    seed: int,
    town: str | None,
    routes: Path,
    fallback: bool = False,
    route_set: str | None = None,
    route_index: int | None = None,
):
    """The LiteSim scenario with its route replaced by the CARLA start/goal from carla_routes.yaml (G2).

    fallback=True (scripts, bridge): a missing entry yields a marker route that CarlaSim resolves against the loaded
    town (scenario_setup.spawn_point_route), so G1 smoke runs before G2 fills the file."""
    table = yaml.safe_load(Path(routes).read_text()) or {}
    entry = (
        table.get(f"{family}_{route_set}")
        if route_set
        else table.get(f"{family}_{seed}") or table.get(family)
    )
    if isinstance(entry, list) and entry:
        entry = entry[(seed if route_index is None else route_index) % len(entry)]
    if entry is None:
        if not fallback:
            raise LookupError(f"no CARLA route for {family} seed {seed}: add one to {routes}")
        # ECC-43: fallback route is resolved on the live map (spawn point 0 to a seed-chosen spawn point, 300-600 m)
        return dataclasses.replace(
            sc, route=None, carla_route={"town": town or "Town03_Opt", "spawn_fallback": True}
        )
    if "scenario" in entry:  # the family's config ranges for this route set (e.g. highway speeds)
        from hybrid_av.scenarios import make_scenario

        sc = make_scenario(family, seed, entry["scenario"])
    # a `site` entry names a map search (scenario_setup.resolve_site) that CarlaSim runs at reset in place of start/goal
    keys = ("town", "site") if "site" in entry else ("town", "start", "goal")
    route = {k: entry[k] for k in keys} | {k: entry[k] for k in ("cache", "via") if k in entry}
    route["town"] = town or route["town"]
    # the LiteSim time limit was computed for LiteSim's route; CarlaSim redoes it for the planned CARLA route
    route["time_from_route"] = True
    # optional wet-curve variant (E1): the zone in CARLA-route s (LiteSim's zone lies past the end of a short CARLA route),
    # the entry speed, the calibrated tire scale and the LiteSim wetness cue
    route |= {k: entry[k] for k in ("tire_friction_scale", "wetness_cue", "time_limit_speed") if k in entry}
    changes = {}
    if "friction_zone" in entry:
        changes["friction_zones"] = (FrictionZone(*entry["friction_zone"]),)
    if "zone_start_range" in entry:  # own stream (seed + 1): independent of the entry-speed draw
        lo, hi = entry["zone_start_range"]
        z = FrictionZone(*entry["friction_zone"])
        start = float(np.random.default_rng(seed + 1).uniform(lo, hi))
        changes["friction_zones"] = (dataclasses.replace(z, s_start=start),)
    if "start_speed" in entry:
        changes["ego_start_speed"] = float(entry["start_speed"])
    if "start_speed_range" in entry:  # one draw per seed, so seeds are not copies of one run
        lo, hi = entry["start_speed_range"]
        changes["ego_start_speed"] = float(np.random.default_rng(seed).uniform(lo, hi))
    return dataclasses.replace(sc, route=None, carla_route=route, **changes)


def plain_scenario(carla_route: dict, ego_start_speed: float = 0.0, friction_zones=()):
    """An empty-road scenario (no traffic, no controls) for calibration drives."""
    from hybrid_av.sim.base import Scenario

    return Scenario(
        "calibration", 0, None, carla_route, tuple(friction_zones), 1.0, (), (), (), 1e9, ego_start_speed
    )


def straight_route(points: dict, town: str, length: float = 190.0) -> dict:
    """carla_route along the fixture's `straight` start for `length` m (the fixture guarantees >= 200 m)."""
    import math

    x, y, z, yaw = points["straight"]
    return {
        "town": town,
        "start": [x, y, z, yaw],
        "goal": [x + length * math.cos(math.radians(yaw)), y + length * math.sin(math.radians(yaw)), z],
    }
