"""Scenario script triggers (02-architecture.md section 3); pure, shared by LiteSim and the CARLA director."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Trigger:
    kind: Literal["time", "ego_s", "ego_ttc", "ego_dist"]
    value: float
    actor_id: int | None = None


@dataclass(frozen=True, slots=True)
class ScriptStep:
    when: Trigger
    action: Literal["walk", "cut_in", "brake", "stop", "go", "set_speed"]
    params: dict[str, float]


def fired(trig: Trigger, t: float, ego_s: float, ego_v: float, actor_s: dict[int, float]) -> bool:
    """`actor_s` holds each actor's conflict-point arc length; ttc uses a 0.1 m/s speed floor."""
    if trig.kind == "time":
        return t >= trig.value
    if trig.kind == "ego_s":
        return ego_s >= trig.value
    gap = actor_s[trig.actor_id] - ego_s
    if trig.kind == "ego_dist":
        return gap <= trig.value
    return gap / max(ego_v, 0.1) < trig.value
