"""Stamp-to-step mapping around OddMonitor and Supervisor (rclpy-free, host-testable)."""

from __future__ import annotations

from collections import deque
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
        self.flagged: dict[
            str, float
        ] = {}  # sensor -> stamp of its last "<sensor>:frozen|stale" watchdog row
        self.prev_misses: dict[str, int] = {}
        self.miss_log: deque[tuple[int, int]] = deque()  # (tick, new misses), last 100 ticks
        self.ego: EgoState | None = None
        self.loc_sigma, self.mu_est, self.speed_limit = 0.0, 1.0, 0.0
        self._last_tick = -1

    def on_health(self, node: str, stamp_s: float, deadline_misses: int = 0) -> None:
        if ":" in node:
            name, state = node.rsplit(":", 1)
            if state in ("frozen", "stale"):  # the watchdog repeats the row every tick while the flag is set
                self.flagged[next((k for k in SENSORS if name.startswith(k)), name)] = stamp_s
                return
            (self.dead.add if state == "DEAD" else self.dead.discard)(name)
            return
        if node in SENSORS or node.startswith("radar"):
            self.last_seen[node] = stamp_s
        prev = self.prev_misses.get(
            node, deadline_misses
        )  # cumulative count: the first report is the baseline
        self.prev_misses[node] = deadline_misses
        if deadline_misses > prev:
            self.miss_log.append((round(stamp_s / self.dt), deadline_misses - prev))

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
        while self.miss_log and self.miss_log[0][0] <= tick - 100:
            self.miss_log.popleft()
        stale_s = self.cfg["sensor_stale_s"]
        alive = {k: now - t <= stale_s for k, t in self.last_seen.items()}
        for k, t in self.flagged.items():
            alive[k] = alive.get(k, True) and now - t > stale_s
        radars = [v for k, v in alive.items() if k.startswith("radar")]
        # shortcut: planner no-solution is held at 0, waiting for planner_node (X2 A14)
        x = OddInputs(now, self.mu_est, self.speed_limit, True, None, None, alive.get("lidar", True),
                      any(radars) if radars else True, self.loc_sigma, None, alive,
                      sum(n for _, n in self.miss_log), 0)  # fmt: skip
        faults = fault_names(x, frozenset(self.dead), self.cfg)
        # a sensor whose loss is only degradable or a note must not also exit the ODD
        keep = {k: v for k, v in alive.items() if self.sup.fault_class(_LOST.get(k, "radar_one_lost")) in ("tor", "critical")}  # fmt: skip
        odd = self.mon.update(replace(x, sensor_alive=keep))
        takeover = self.driver.takeover(now, self.sup.tor_start_t)
        return odd, self.sup.step(now, odd, faults, takeover, self.ego, None)
