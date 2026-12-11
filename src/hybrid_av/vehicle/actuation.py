"""Control (delta, ax) → CARLA-style actuator command; see Plan/01-theory/vehicle-model.md §8."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.types import ActuatorCommand, Control
from hybrid_av.vehicle.params import VehicleParams

HOLD_SPEED, HOLD_BRAKE = 0.3, 0.3  # table path: below this speed a non-positive request holds the car


@dataclass(frozen=True, slots=True)
class LongitudinalMap:
    throttle_gain: float = 0.35  # throttle per m/s² of required drive accel
    throttle_bias: float = 0.10
    brake_gain: float = 0.20  # brake per m/s² of required decel
    coast_band: float = 0.2  # |ax| below this → no throttle, no brake
    # Optional table (replaces the linear law, rolling/drag_coeff are then ignored): table_accels[i][j] is the NET
    # accel at table_speeds[i] m/s and table_throttles[j] (non-decreasing in j; throttle 0 is the coast row, <= 0).
    # With a table, brake supplies the decel beyond coasting and coast_band is the deadband below the coast accel.
    table_speeds: tuple[float, ...] = ()
    table_throttles: tuple[float, ...] = ()
    table_accels: tuple[tuple[float, ...], ...] = ()
    # Optional brake table (table maps only): brake_decels[i] is the extra decel beyond coasting at brake_levels[i]
    # (levels start at 0.0; decels >= 0, non-decreasing). Empty -> the linear brake_gain law.
    brake_levels: tuple[float, ...] = ()
    brake_decels: tuple[float, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LongitudinalMap":
        return load_dataclass(cls, path)


def _net_accels(lm: LongitudinalMap, vx: float) -> np.ndarray:
    """Net accel per table throttle level at `vx` (interpolated across the speed nodes)."""
    net = np.array([np.interp(abs(vx), lm.table_speeds, col) for col in zip(*lm.table_accels, strict=True)])
    if abs(vx) < lm.table_speeds[0]:  # coast decel is ~proportional to speed: goes to 0 at standstill
        net[0] = lm.table_accels[0][0] * abs(vx) / lm.table_speeds[0]
    return net


def coast_accel(lm: LongitudinalMap, vx: float) -> float:
    """Net accel at throttle 0 and no brake at `vx` (table maps only)."""
    return float(_net_accels(lm, vx)[0])


def drive_throttle(lm: LongitudinalMap, vx: float, required: float) -> float:
    """Throttle in [0, 1] for `required` m/s²: the table inverted at `vx` (required = desired net accel), else the
    linear law (required = drive accel beyond the resistances)."""
    if lm.table_speeds:
        return float(np.clip(np.interp(required, _net_accels(lm, vx), lm.table_throttles), 0.0, 1.0))
    return float(np.clip(lm.throttle_bias + lm.throttle_gain * required, 0.0, 1.0))


def brake_for(lm: LongitudinalMap, d: float) -> float:
    """Smallest brake in [0, 1] giving `d` > 0 m/s² of decel beyond coasting. The flat dead zone is skipped (a small d
    gives its upper edge) and a d past the table gives its first saturating level."""
    if not lm.brake_levels:
        return float(np.clip(lm.brake_gain * d, 0.0, 1.0))
    lv, dec = np.array(lm.brake_levels), np.array(lm.brake_decels)
    keep = np.flatnonzero(np.diff(dec, prepend=-1.0) > 0)  # first level of each strict rise
    keep[0] = np.flatnonzero(dec == dec[0])[-1]  # the dead zone starts at its upper edge
    return float(np.clip(np.interp(d, dec[keep], lv[keep]), 0.0, 1.0))


def control_to_actuator(u: Control, vx: float, p: VehicleParams, lm: LongitudinalMap) -> ActuatorCommand:
    f = np.interp(abs(vx), p.steer_curve_v, p.steer_curve_k)  # CARLA reduces the wheel angle with speed
    steer = float(np.clip(-u.delta / (p.max_steer_wheel * f), -1.0, 1.0))  # CARLA: positive = right
    throttle = brake = 0.0
    if lm.table_speeds:
        a0 = coast_accel(lm, vx)
        if abs(vx) < HOLD_SPEED and u.ax <= 0:  # standstill hold
            brake = HOLD_BRAKE
        elif u.ax >= a0:
            throttle = drive_throttle(lm, vx, u.ax)
        elif u.ax >= a0 - lm.coast_band:
            pass  # coast
        else:
            brake = brake_for(lm, a0 - u.ax)
    elif abs(u.ax) >= lm.coast_band:
        required = u.ax + p.rolling + p.drag_coeff * vx**2
        if required > 0:
            throttle = drive_throttle(lm, vx, required)
        else:
            brake = float(np.clip(lm.brake_gain * -required, 0.0, 1.0))
    return ActuatorCommand(steer=steer, throttle=throttle, brake=brake)


class AccelFeedback:
    """Integral correction on measured acceleration around the `control_to_actuator` feedforward: the table's coast row
    is not the plant's in every drivetrain state (a car launched by setting its velocity coasts at ~-0.2 m/s², not the
    table's -5), so a braking request would otherwise map to throttle. i += ki (ax_cmd - a_meas) dt, ax_ff = ax + i.
    a_meas is the backward difference of vx, low-passed (tau 0.15 s: ~3 ticks, above the 0.05 s sample noise yet inside
    the ~0.2-0.3 s plant lag so the loop stays damped). Frozen below HOLD_SPEED and after an override tick; no
    integration further into a saturated throttle/brake."""

    def __init__(self, dt: float = 0.05, tau: float = 0.15, ki: float = 3.0, limit: float = 6.0):
        self.dt, self.ki, self.limit, self.alpha = dt, ki, limit, dt / (tau + dt)
        self.reset()

    def reset(self) -> None:
        self.i, self.a, self._v, self._ax, self._sat = 0.0, 0.0, None, None, 0

    def _measure(self, vx: float) -> None:
        if self._v is not None:
            self.a += self.alpha * ((vx - self._v) / self.dt - self.a)
        self._v = vx

    def override(self) -> None:
        """A fallback/AEB/stop command replaced this tick's: the next tick must not integrate against it."""
        self._ax = None

    def command(self, u: Control, vx: float, p: VehicleParams, lm: LongitudinalMap) -> ActuatorCommand:
        moving = self._v is not None and min(abs(vx), abs(self._v)) >= HOLD_SPEED
        self._measure(vx)
        if self._ax is not None and moving:
            e = self._ax - self.a
            if e * self._sat <= 0:  # not into a saturated actuator
                self.i = float(np.clip(self.i + self.ki * e * self.dt, -self.limit, self.limit))
        self._ax = u.ax
        cmd = control_to_actuator(replace(u, ax=u.ax + self.i), vx, p, lm)
        self._sat = 1 if cmd.throttle >= 1.0 else -1 if cmd.brake >= 1.0 else 0
        return cmd
