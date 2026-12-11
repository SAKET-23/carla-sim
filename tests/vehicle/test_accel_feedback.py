"""Closed-loop acceleration correction (AccelFeedback) against a point-mass plant whose coast law differs from the
stack's LongitudinalMap."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from hybrid_av.types import Control
from hybrid_av.vehicle.actuation import AccelFeedback, LongitudinalMap, _net_accels, control_to_actuator
from hybrid_av.vehicle.params import VehicleParams

ROOT = Path(__file__).resolve().parents[2]
P = VehicleParams.from_yaml(ROOT / "configs/vehicle/carla_model3.yaml")
LM = LongitudinalMap.from_yaml(ROOT / "configs/vehicle/carla_model3_longitudinal.yaml")
DT = 0.05


def plant_a(lm: LongitudinalMap, v: float, throttle: float, brake: float) -> float:
    a = float(np.interp(throttle, lm.table_throttles, _net_accels(lm, v)))
    return a - float(np.interp(brake, lm.brake_levels, lm.brake_decels))  # brake: decel beyond coasting


def run(speeds, shift, fb_on, T):
    """speeds: f(t) -> (v_ref, ax_cmd or None); the plant is LM with every table accel shifted by `shift`."""
    true = replace(LM, table_accels=tuple(tuple(x + shift for x in r) for r in LM.table_accels))
    fb, v, rows = AccelFeedback(DT), speeds(0)[0], []
    for k in range(int(T / DT)):
        vref, ax = speeds(k * DT)
        if ax is None:  # P speed controller: ax = 1.5 (vref - v), the stack's MPC role
            ax = float(np.clip(1.5 * (vref - v), -4.5, 2.0))
        cmd = fb.command(Control(0.0, ax), v, P, LM) if fb_on else control_to_actuator(Control(0.0, ax), v, P, LM)
        a = plant_a(true, v, cmd.throttle, cmd.brake)
        v += a * DT
        rows.append((k * DT, v, a, cmd.throttle, cmd.brake))
    return np.array(rows)


def decel_test(shift, fb_on):
    return run(lambda t: (13.0, -3.0), shift, fb_on, 3.0)


def test_weak_coast_bug_reproduced_without_feedback():
    r = decel_test(+5.0, False)  # plant coasts at ~-0.2 where the map says -5.2
    assert -r[-1, 2] < 1.0 and r[-1, 4] == 0.0 and r[-1, 3] > 0.0  # throttle, no real braking


def test_weak_coast_converges_to_brake():
    r = decel_test(+5.0, True)
    late = r[(r[:, 0] >= 1.0) & (r[:, 0] < 1.5)]
    assert abs(-late[:, 2].mean() - 3.0) < 0.5
    assert late[-1, 4] > 0.0 and late[-1, 3] == 0.0  # the command switched to brake


def test_strong_coast_converges():
    r = run(lambda t: (13.0, -1.0), -2.0, True, 3.0)  # plant coasts 2 m/s2 harder than the map
    late = r[(r[:, 0] >= 1.0) & (r[:, 0] < 2.0)]
    assert abs(-late[:, 2].mean() - 1.0) < 0.5


def test_speed_step_no_overshoot_no_chatter():
    for shift in (0.0, 4.0, -2.0):
        r = run(lambda t: (10.0 if t < 8 else 6.0, None), shift, True, 16.0)
        assert r[160:, 1].min() > 6.0 - 0.5, shift  # undershoot of the target (overshoot of the step)
        assert r[60:160, 1].max() < 10.0 + 0.5, shift  # after the 3 s learning of a 4 m/s2 mismatch
        sign = np.sign(r[:, 3] - r[:, 4])
        flips = np.abs(np.diff(sign[sign != 0])).sum() / 2  # sign changes of (throttle - brake)
        assert flips / 16.0 <= 1.0, (shift, flips)  # at most 1 per second


def test_frozen_at_standstill_and_after_override():
    fb = AccelFeedback(DT)
    for _ in range(40):
        fb.command(Control(0.0, -3.0), 0.1, P, LM)  # below HOLD_SPEED
    assert fb.i == 0.0
    fb.reset()
    fb.command(Control(0.0, -3.0), 12.9, P, LM)
    fb.override()  # fallback/AEB/stop sent the command
    fb.command(Control(0.0, -3.0), 12.9, P, LM)
    assert fb.i == 0.0
    fb.command(Control(0.0, -3.0), 12.9, P, LM)
    assert fb.i < 0.0  # integrates again once the MPC's command is the one sent
    fb.reset()
    assert fb.i == 0.0
