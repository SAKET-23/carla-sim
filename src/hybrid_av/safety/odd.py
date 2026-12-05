"""ODD monitor: seven dimensions, each with debounce and re-entry hysteresis (topic §4.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybrid_av.planning.route import Route
from hybrid_av.types import OddStatus


@dataclass(frozen=True, slots=True)
class OddInputs:
    t: float
    mu_est: float
    speed_limit_ahead: float
    lane_present: bool
    camera_conf: float | None
    camera_sat: float | None
    lidar_ok: bool
    radar_ok: bool
    loc_sigma: float
    gnss_age: float | None
    sensor_alive: dict[str, bool]
    deadline_misses_100: int
    planner_no_solution_2s: int


def lookahead_m(v: float, tor_s: float = 10.0, a_stop: float = 4.0) -> float:
    return v * tor_s + v * v / (2.0 * a_stop)


def road_ahead(route: Route, s: float, dist: float, lane_end_s: float | None) -> tuple[bool, float]:
    """(lane present over [s, s+dist], max speed limit over it)."""
    i, j = (int(np.searchsorted(route.s, q)) for q in (s, s + dist))
    lim = float(route.speed_limit[min(i, len(route.s) - 1) : min(j, len(route.s) - 1) + 1].max())
    return lane_end_s is None or lane_end_s >= s + dist, lim


class _Dim:
    def __init__(self, debounce: int, clear_n: int) -> None:
        self.n, self.clear_n, self.bad, self.good, self.violated = max(1, debounce), clear_n, 0, 0, False

    def step(self, bad: bool) -> bool:
        if not self.violated:
            self.bad = self.bad + 1 if bad else 0
            if self.bad >= self.n:
                self.violated, self.good = True, 0
        else:
            self.good = 0 if bad else self.good + 1
            if self.good >= self.clear_n:
                self.violated, self.bad = False, 0
        return self.violated


class OddMonitor:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        k = round(cfg["hysteresis_s"] * cfg["monitor_hz"])
        names = ("road", "friction", "visibility", "localisation", "sensors", "compute", "planner")
        self.dims = {n: _Dim(cfg[n]["debounce"], k) for n in names}
        self.cause = ""

    def _camera_ok(self, x: OddInputs) -> bool:
        if x.camera_conf is None:
            return True
        lo, hi = self.cfg["cam_conf_min"], self.cfg["sat_max"]
        if lo is None:
            raise ValueError("cam_conf_min is null (calibrate in B2) but camera_conf was given")
        if x.camera_sat is not None and hi is None:
            raise ValueError("sat_max is null (calibrate in B2) but camera_sat was given")
        return x.camera_conf >= lo and (x.camera_sat is None or x.camera_sat < hi)

    def update(self, x: OddInputs) -> OddStatus:
        c = self.cfg
        bad = {
            "road": not x.lane_present or x.speed_limit_ahead > c["road"]["speed_limit_max"],
            "friction": x.mu_est < c["friction"]["mu_min"],
            "visibility": not (self._camera_ok(x) or (x.lidar_ok and x.radar_ok)),
            "localisation": x.loc_sigma >= c["localisation"]["sigma_max"],
            "sensors": not all(x.sensor_alive.values()),
            "compute": x.deadline_misses_100 >= c["compute"]["misses_max"],
            "planner": x.planner_no_solution_2s >= c["planner"]["no_solution_max"],
        }
        violated = tuple(n for n, d in self.dims.items() if d.step(bad[n]))
        stale = x.gnss_age is not None and x.gnss_age > c["localisation"]["gnss_stale_s"]
        self.cause = "gnss" if "localisation" in violated and stale else ""
        return OddStatus(not violated, violated, x.mu_est, x.loc_sigma)
