"""L3/L4 supervisor state machine (topic §4.2) and the fault set it consumes (§4.4). Pure; steps at 10 Hz."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from hybrid_av.safety.fallback import FallbackConfig, a_stop
from hybrid_av.safety.odd import OddInputs
from hybrid_av.types import EgoState, LanePlan, OddStatus

RANK = {"note": 0, "degradable": 1, "tor": 2, "critical": 3}
NODE_FAULT = {
    "localization_node": "localization_dead",
    "mpc_node": "controller_dead",
    "planner_node": "planner_dead",
    "detection_node": "detection_dead",
    "tracker_node": "tracker_dead",
}
MRM_STATES = ("MRM", "MRM_IMMEDIATE")
STOP_SPEED = 0.1  # m/s


@dataclass(frozen=True, slots=True)
class SupervisorOutput:
    state: str
    cause: str
    tor_remaining: float
    speed_scale: float
    headway_scale: float
    mrm_variant: Literal["", "pull_over", "in_lane_stop"]
    hazard_lights: bool


def mrm_decel(variant: str, mu_est: float, cfg: dict, fb: FallbackConfig) -> float:
    return min(cfg["a_profile"][variant], a_stop(mu_est, fb))  # a_stop is the one friction formula


def fault_names(x: OddInputs, dead_nodes: frozenset[str], cfg: dict) -> frozenset[str]:
    """cfg needs cam_conf_min and sat_max (the odd.yaml calibration) next to the supervisor keys."""
    alive, f = x.sensor_alive, set()
    lo, hi = cfg.get("cam_conf_min"), cfg.get("sat_max")
    blind = (x.camera_conf is not None and lo is not None and x.camera_conf < lo) or (
        x.camera_sat is not None and hi is not None and x.camera_sat >= hi
    )
    if alive.get("camera") is False or blind:
        f.add("camera_lost")
    if alive.get("lidar") is False or not x.lidar_ok:
        f.add("lidar_lost")
    radars = [v for k, v in alive.items() if k.startswith("radar")]
    if not x.radar_ok or (radars and not any(radars)):
        f.add("radar_all_lost")
    elif radars and not all(radars):
        f.add("radar_one_lost")
    f |= {n + "_lost" for n in ("gnss", "imu") if alive.get(n) is False}
    return frozenset(f | {NODE_FAULT[n] for n in dead_nodes if n in NODE_FAULT})


class Supervisor:
    def __init__(
        self,
        mode: Literal["l3", "l4"],
        cfg: dict,
        tor_s: float = 10.0,
        shoulder_fn: Callable[[EgoState, LanePlan | None], float | None] | None = None,
    ) -> None:
        self.mode, self.cfg, self.shoulder_fn = (
            mode,
            cfg,
            shoulder_fn,
        )  # shoulder_fn: used by A7's variant choice
        self.tor_steps, self.hold_steps = round(tor_s * cfg["step_hz"]), round(cfg["hold_s"] * cfg["step_hz"])
        self.state, self.tor_steps_left, self.clear_steps, self.tor_start_t = "NOMINAL", 0, 0, None
        self.variant, self._pull = (
            "in_lane_stop",
            None,
        )  # _pull: (x, y, distance to the shoulder) at MRM start

    def fault_class(self, f: str) -> str:
        c = self.cfg
        if f == "lidar_lost":
            if c["localization_uses_lidar"]:  # localisation dependence wins over stereo (topic §4.4)
                return "critical"
            return "degradable" if c["lidar_lost_with_stereo"] == "degraded" else "tor"
        if f in ("detection_dead", "tracker_dead"):
            return "tor" if c["mapping_on"] else "critical"
        return c["classes"][self.mode][f]

    def choose_variant(
        self, odd: OddStatus, faults: frozenset[str], ego: EgoState, plan: LanePlan | None
    ) -> str:
        """pull_over only on the frenet planner, with no fault, localisation healthy and a shoulder within d_pull.
        shoulder_fn returns the distance to the shoulder, or None when there is none or the ego is already on it."""
        d = self.shoulder_fn(ego, plan) if self.shoulder_fn and self.cfg.get("planner") == "frenet" else None
        if faults or "localisation" in odd.violated or d is None or d > self.cfg["d_pull"]:
            return "in_lane_stop"
        self._pull = (ego.x, ego.y, d)
        return "pull_over"

    def abort_pull_over(self) -> None:
        """A hazard (AEB engaged) needs braking in lane: drop the pull-over for good."""
        self.variant = "in_lane_stop"

    def _to(self, new: str, t: float) -> None:
        self.state = new
        if new == "TOR":
            self.tor_steps_left, self.tor_start_t = self.tor_steps, t

    def step(
        self, t: float, odd: OddStatus, faults: frozenset[str], driver_takeover: bool,
        ego: EgoState, plan: LanePlan | None,
    ) -> SupervisorOutput:  # fmt: skip
        cls = {f: self.fault_class(f) for f in faults}
        worst = max((RANK[c] for c in cls.values()), default=-1)
        if {"camera_lost", "lidar_lost"} <= faults:
            worst = RANK["critical"]
        degr = [f for f, c in cls.items() if c == "degradable"]
        tor_able = worst == RANK["tor"] or not odd.inside
        s, l3 = self.state, self.mode == "l3"
        if s == "TOR":
            self.tor_steps_left -= 1
        self.clear_steps = 0 if degr else self.clear_steps + 1
        rows = (  # first match fires
            (worst == RANK["critical"] and s not in ("MANUAL", "STOPPED", "MRM_IMMEDIATE"), "MRM_IMMEDIATE"),
            (tor_able and s in ("NOMINAL", "DEGRADED") and l3, "TOR"),
            (tor_able and s in ("NOMINAL", "DEGRADED"), "MRM"),
            (s == "NOMINAL" and bool(degr), "DEGRADED"),
            (s == "DEGRADED" and self.clear_steps >= self.hold_steps, "NOMINAL"),
            (s == "TOR" and driver_takeover, "MANUAL"),
            (s == "TOR" and self.tor_steps_left <= 0, "MRM"),
            (s == "MRM" and driver_takeover and l3, "MANUAL"),
            (s in MRM_STATES and ego.vx < STOP_SPEED, "STOPPED"),
        )  # fmt: skip
        for hit, new in rows:
            if hit:
                self._to(new, t)
                break
        if self.state in MRM_STATES and self.state != s:  # variant fixed at MRM start; critical means in lane
            self.variant = (
                "in_lane_stop"
                if self.state == "MRM_IMMEDIATE"
                else self.choose_variant(odd, faults, ego, plan)
            )
        elif self.state in MRM_STATES and self.variant == "pull_over":
            x0, y0, d = self._pull  # type: ignore[misc]
            left = self.shoulder_fn(ego, plan)  # type: ignore[misc]
            if left is None or math.hypot(ego.x - x0, ego.y - y0) >= d:
                self.variant = "in_lane_stop"  # arrived on the shoulder, or the lane change missed its deadline: stop here
        s = self.state
        d = self.cfg["degraded"]
        scales = [d[f].get("speed_scale", 1.0) for f in degr] + (
            [self.cfg["tor_speed_scale"]] if s == "TOR" else []
        )
        stopping = s in (*MRM_STATES, "STOPPED")
        return SupervisorOutput(
            state=s,
            cause=",".join(sorted(faults | set(odd.violated))),
            tor_remaining=self.tor_steps_left / self.cfg["step_hz"] if s == "TOR" else 0.0,
            speed_scale=min(scales, default=1.0),
            headway_scale=max([d[f].get("headway_scale", 1.0) for f in degr], default=1.0),
            mrm_variant=self.variant if s in MRM_STATES else "in_lane_stop" if stopping else "",
            hazard_lights=stopping,
        )
