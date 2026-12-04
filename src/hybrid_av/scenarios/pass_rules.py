"""Pass rules of the X7 families (topics/scenarios-and-l3l4-supervision.md section 4.7), decided from the log.

Each rule takes one flat dict: the episode trace plus the keys of `trace_meta` (`rule_input` builds it from a
Scenario and an EpisodeResult; supervisor and ODD logs are added by the caller under the keys named per rule).
"""

from collections.abc import Callable

import numpy as np

from hybrid_av.eval.collisions import at_fault

_COLLISIONS = (1, 2, 3)  # eval.runner.INFRACTION_KEYS: pedestrian, vehicle, static
_PED_ID, _LEAD_ID = 3, 1  # fixed actor ids of occluded_pedestrian and lead_hard_brake
_PED_RADIUS = 0.25  # m, half of the 0.5 m LiteSim body
_DETECT_S = 0.5  # S5: fault to first supervisor message naming it
_SIGMA_EXIT = 0.5  # m, ODD `localisation` is inside iff loc_sigma < this (K-11)
_STOP_GAP, _CLEARANCE = 1.0, 0.5  # m, S3 and S8 stop short of the obstacle / pass beside it


def rule_input(scn, res) -> dict:
    """Trace plus the scenario facts the rules need: completion, and the first in-lane obstacle's box."""
    d = {**res.trace, "route_completion": res.route_completion}
    block = [a for a in scn.actors if a.kind in ("parked", "static_obstacle") and a.params["lateral"] == 0.0]
    if block:
        first = min(block, key=lambda a: a.params["s"]).params
        d |= {"block_s": first["s"], "block_length": first["length"], "block_width": first["width"]}
    return d


def _collided(d: dict) -> bool:
    return bool(np.isin(d["infraction"], _COLLISIONS).any())


def _ego_frame(d: dict, actor: int) -> tuple[np.ndarray, np.ndarray]:
    """Actor centre in the ego box frame per tick (box centred `off` ahead of the CG)."""
    off, psi = d["ego_box"][2], d["psi"]
    cx, cy = d["x"] + off * np.cos(psi), d["y"] + off * np.sin(psi)
    dx, dy = d[f"act{actor}_x"] - cx, d[f"act{actor}_y"] - cy
    return np.cos(psi) * dx + np.sin(psi) * dy, -np.sin(psi) * dx + np.cos(psi) * dy


def occluded_pedestrian(d: dict) -> bool:
    """A car or obstacle is never hidden, so hitting one is the ego's fault; the pedestrian goes by K-3."""
    if np.isin(d["infraction"], _COLLISIONS[1:]).any() or at_fault(d, _PED_ID):
        return False
    u, w = _ego_frame(d, _PED_ID)
    length, width, _ = d["ego_box"]
    gap = np.hypot(np.maximum(np.abs(u) - length / 2, 0.0), np.maximum(np.abs(w) - width / 2, 0.0))
    return bool(np.nanmin(gap - _PED_RADIUS) >= 1.0 or d["vx"][-1] < 0.1)


def friction_drop(d: dict) -> bool:
    return bool(np.abs(d["cross_track"]).max() < 1.0)


def sensor_failure(d: dict) -> bool:
    """`fault_t`, `detect_t` (None: never named), `states` and `expected_states` (section 4.4), as lists."""
    return (
        d["detect_t"] is not None
        and d["detect_t"] - d["fault_t"] < _DETECT_S
        and list(d["states"]) == list(d["expected_states"])
    )


def gnss_denied_tunnel(d: dict) -> bool:
    """`loc_sigma`, `odd_inside`, `cause` (strings) per step: ODD exit exactly at sigma >= 0.5, cause gnss_lost."""
    out = np.asarray(d["loc_sigma"]) >= _SIGMA_EXIT
    if not np.array_equal(~np.asarray(d["odd_inside"], bool), out):
        return False
    return not out.any() or "gnss_lost" in d["cause"][int(np.argmax(out))]


def lead_hard_brake(d: dict) -> bool:
    return not at_fault(d, _LEAD_ID)


def unprotected_left(d: dict) -> bool:
    """The stream has the right of way: any collision while the ego moves fails; the turn must be completed."""
    rows = np.flatnonzero(np.isin(d["infraction"], _COLLISIONS))
    return not (rows.size and d["vx"][rows[0]] > 0.1) and d["route_completion"] >= 1.0


def night_fog(d: dict) -> bool:
    """LiteSim: ODD part only. `odd_causes` lists the cause string of every ODD step."""
    return any("visibility" in c for c in d["odd_causes"])


def _stop_gap(d: dict) -> float:
    """Final ego front to the obstacle's rear edge."""
    length, _, off = d["ego_box"]
    return float(d["block_s"] - d["block_length"] / 2 - (d["x"][-1] + off + length / 2))


def construction_bypass(d: dict) -> bool:
    """Stop variant: no contact, stopped at least 1 m before the first cone."""
    return not _collided(d) and d["vx"][-1] < 0.1 and _stop_gap(d) >= _STOP_GAP


def stopped_vehicle(d: dict) -> bool:
    """No contact, and either stopped >= 1 m behind or passed with >= 0.5 m clearance."""
    if _collided(d):
        return False
    length, width, off = d["ego_box"]
    alongside = np.abs(d["x"] + off - d["block_s"]) < (length + d["block_length"]) / 2
    clear = alongside.any() and np.abs(d["y"][alongside]).min() - (width + d["block_width"]) / 2 >= _CLEARANCE
    return bool(clear or (d["vx"][-1] < 0.1 and _stop_gap(d) >= _STOP_GAP))


PASS_RULES: dict[str, Callable[[dict], bool]] = {
    f.__name__: f
    for f in (
        occluded_pedestrian, friction_drop, sensor_failure, gnss_denied_tunnel, lead_hard_brake,
        unprotected_left, night_fog, construction_bypass, stopped_vehicle,
    )
}  # fmt: skip
