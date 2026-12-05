"""Stamp-to-step mapping around OddMonitor and Supervisor (rclpy-free, host-testable)."""

from __future__ import annotations

from dataclasses import replace

from hybrid_av.safety.odd import OddInputs, OddMonitor
from hybrid_av.safety.supervisor import Supervisor, SupervisorOutput, fault_names
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.types import EgoState, OddStatus

SENSORS = (
    "camera",
    "lidar",
    "gnss",
    "imu",
)  # plain NodeHealth names; "radar*" too. "<node>:<STATE>" rows are the watchdog's
_LOST = {"camera": "camera_lost", "lidar": "lidar_lost", "gnss": "gnss_lost", "imu": "imu_lost"}


class SupervisorCore:
    def __init__(self, mode, sup_cfg: dict, odd_cfg: dict, tor_s: float | None = None, dt: float = 0.05,
                 driver_reaction_s: float | None = None) -> None:  # fmt: skip
        self.cfg = {**odd_cfg, **sup_cfg}
        self.sup = Supervisor(mode, self.cfg, sup_cfg["tor_s"] if tor_s is None else tor_s)
        self.mon, self.driver = OddMonitor(odd_cfg), ScriptedDriver(driver_reaction_s)
        self.dt, self.stride = dt, round(1.0 / (sup_cfg["step_hz"] * dt))
        self.last_seen: dict[str, float] = {}
        self.dead: set[str] = set()
        self.ego: EgoState | None = None
        self.loc_sigma, self.mu_est, self.speed_limit = 0.0, 1.0, 0.0
        self._last_tick = -1

    def on_health(self, node: str, stamp_s: float) -> None:
        if ":" in node:
            name, state = node.rsplit(":", 1)
            (self.dead.add if state == "DEAD" else self.dead.discard)(name)
        elif node in SENSORS or node.startswith("radar"):
            self.last_seen[node] = stamp_s

    def on_ego(self, ego: EgoState, loc_sigma: float) -> None:
        self.ego, self.loc_sigma = ego, loc_sigma

    def on_context(self, mu_est: float | None = None, speed_limit: float | None = None) -> None:
        self.mu_est = self.mu_est if mu_est is None else mu_est
        self.speed_limit = self.speed_limit if speed_limit is None else speed_limit

    def on_clock(self, now: float) -> tuple[OddStatus, SupervisorOutput] | None:
        tick = round(now / self.dt)
        fresh, self._last_tick = tick != self._last_tick, max(self._last_tick, tick)
        if not fresh or tick % self.stride or self.ego is None:
            return None
        alive = {k: now - t <= self.cfg["sensor_stale_s"] for k, t in self.last_seen.items()}
        radars = [v for k, v in alive.items() if k.startswith("radar")]
        # shortcut: no source topics yet for compute misses and planner no-solution, held at 0 until A8/planner_node
        x = OddInputs(now, self.mu_est, self.speed_limit, True, None, None, alive.get("lidar", True),
                      any(radars) if radars else True, self.loc_sigma, None, alive, 0, 0)  # fmt: skip
        faults = fault_names(x, frozenset(self.dead), self.cfg)
        # a sensor whose loss is only degradable or a note must not also exit the ODD
        keep = {k: v for k, v in alive.items() if self.sup.fault_class(_LOST.get(k, "radar_one_lost")) in ("tor", "critical")}  # fmt: skip
        odd = self.mon.update(replace(x, sensor_alive=keep))
        takeover = self.driver.takeover(now, self.sup.tor_start_t)
        return odd, self.sup.step(now, odd, faults, takeover, self.ego, None)
