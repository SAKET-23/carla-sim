"""Seeded scenario builders; ranges live in configs/scenarios/*.yaml (Plan/02-system-design/scenarios.md)."""

import dataclasses
import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from hybrid_av.sim.base import Scenario

# configs are located from the source checkout (parents[3]); an installed wheel will not find them
_CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "scenarios"


def load_config(family: str, overrides: dict | None) -> dict:
    cfg = yaml.safe_load((_CONFIGS / f"{family}.yaml").read_text())
    unknown = sorted(set(overrides or {}) - set(cfg))
    if unknown:
        raise ValueError(f"unknown overrides {unknown} for scenario {family!r}")
    return {**cfg, **(overrides or {})}


def adjacent_lane(c: dict, rng: np.random.Generator) -> str:
    """S3/S8 variant: the YAML lists the choices, an override names one."""
    a = c["adjacent_lane"]
    return a if isinstance(a, str) else str(rng.choice(a))


def make_scenario(
    family: Literal[
        "nominal",
        "wet_curve",
        "merge_deadlock",
        "cross_red",
        "stopped_vehicle",
        "cut_in",
        "lane_change_gap",
        "unprotected_left",
        "occluded_pedestrian",
        "friction_drop",
        "sensor_failure",
        "gnss_denied_tunnel",
        "lead_hard_brake",
        "night_fog",
        "construction_bypass",
        "highway_merge",
    ],
    seed: int,
    overrides: dict | None = None,
) -> Scenario:
    from hybrid_av.scenarios import (
        construction_bypass,
        cross_red,
        cut_in,
        friction_drop,
        gnss_denied_tunnel,
        highway_merge,
        lane_change_gap,
        lead_hard_brake,
        merge_deadlock,
        night_fog,
        nominal,
        occluded_pedestrian,
        sensor_failure,
        stopped_vehicle,
        unprotected_left,
        wet_curve,
    )

    build = {
        "nominal": nominal,
        "wet_curve": wet_curve,
        "merge_deadlock": merge_deadlock,
        "cross_red": cross_red,
        "stopped_vehicle": stopped_vehicle,
        "cut_in": cut_in,
        "lane_change_gap": lane_change_gap,
        "unprotected_left": unprotected_left,
        "occluded_pedestrian": occluded_pedestrian,
        "friction_drop": friction_drop,
        "sensor_failure": sensor_failure,
        "gnss_denied_tunnel": gnss_denied_tunnel,
        "lead_hard_brake": lead_hard_brake,
        "night_fog": night_fog,
        "construction_bypass": construction_bypass,
        "highway_merge": highway_merge,
    }[family].build
    return build(seed, load_config(family, overrides))


def _plain(v):
    """Dataclasses, enums and tuples as YAML-safe builtins."""
    if dataclasses.is_dataclass(v):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v.name if hasattr(v, "name") and hasattr(v, "value") else v


def dump_concrete(scenario: Scenario) -> str:
    """YAML of the values a seed drew; the route is its length and a hash of its (x, y)."""
    d = {f.name: _plain(getattr(scenario, f.name)) for f in dataclasses.fields(scenario) if f.name != "route"}
    if scenario.route is not None:
        r = scenario.route
        xy = np.ascontiguousarray(np.column_stack([r.x, r.y]))
        d["route"] = {"length": float(r.length), "sha256": hashlib.sha256(xy.tobytes()).hexdigest()}
    return yaml.safe_dump(d, sort_keys=False)
