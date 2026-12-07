"""Sensor and node fault events and their effect on the ODD inputs (X7 A8). Pure: no rclpy."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from hybrid_av.safety.odd import OddInputs
from hybrid_av.safety.supervisor import NODE_FAULT


@dataclass(frozen=True, slots=True)
class FaultEvent:
    target: str  # camera | lidar | radar | radar:<i> | imu | gnss | node:<name>
    kind: Literal["dropout", "frozen", "blind", "kill"]
    t_start: float
    duration: float | None


def _active(e: FaultEvent, t: float) -> bool:
    return e.t_start <= t and (e.duration is None or t < e.t_start + e.duration)


def apply_faults(
    x: OddInputs, events: Sequence[FaultEvent], t: float, gnss_sigma_rate: float = 0.0
) -> OddInputs:
    alive = dict(x.sensor_alive)
    kw: dict = {}
    for e in events:
        if not _active(e, t) or e.kind == "kill":
            continue
        if e.target == "camera" and e.kind == "blind":
            kw |= {"camera_conf": 0.0, "camera_sat": 1.0}
        else:
            alive[e.target] = False
            if e.target == "lidar":
                kw["lidar_ok"] = False
            elif e.target == "radar":  # one radar of several (radar:<i>) leaves radar_ok alone: "one lost"
                kw["radar_ok"] = False
            elif e.target == "gnss":
                kw["gnss_age"] = t - e.t_start
                kw["loc_sigma"] = kw.get("loc_sigma", x.loc_sigma) + gnss_sigma_rate * (t - e.t_start)
    return replace(x, sensor_alive=alive, **kw)


def cause_token(e: FaultEvent) -> str:
    if e.target.startswith("node:"):
        n = e.target[5:]
        return NODE_FAULT.get(n, n + "_dead")
    if e.target.startswith("radar:"):
        return "radar_one_lost"
    return {"radar": "radar_all_lost"}.get(e.target, e.target + "_lost")


def active_node_faults(events: Sequence[FaultEvent], t: float) -> frozenset[str]:
    return frozenset(e.target[5:] for e in events if e.kind == "kill" and _active(e, t))


def parse_event(s: str) -> FaultEvent:
    """'target|kind|t_start|duration' (duration 'inf' or '' = forever): the fault_relay_node parameter form."""
    target, kind, t0, dur = s.split("|")
    return FaultEvent(target, kind, float(t0), None if dur in ("", "inf") else float(dur))  # type: ignore[arg-type]


def relay_decision(
    events: Sequence[FaultEvent], target: str, t: float
) -> Literal["pass", "drop", "freeze", "blind"]:
    for e in events:
        if e.target == target and _active(e, t):
            return {"dropout": "drop", "frozen": "freeze", "blind": "blind"}.get(e.kind, "pass")  # type: ignore[return-value]
    return "pass"
