"""Reproduction of the G2 crossing-car swerve with legacy rows (control-1 C1-01).

RESULT: it reproduces once the car crosses after the ego has passed the 4.35 m clearance point (t_cross 2.5-3.5 s,
130 ticks, start x = -9 m, 6 m/s, stop at x = 0): legacy rows reach full lock (|delta| 0.70 rad), e.g. t_cross 3,
x_path 3, y0 -0.05 m: slack 0.25 m, 0.42 m lateral. The earlier sweep (t_cross <= 2.0 s, 60 ticks) lets the car pass
before the ego reaches the clearance, so it never swerved. Spec rows keep |delta| < 0.02 rad on every tick with a yield row in slack
(outside slack the ego may trim a 0.05 m start offset).
"""

import dataclasses
import itertools

import numpy as np

from hybrid_av.mpc.constraints import obstacle_halfplanes
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.swerve_cases import closed_loop_obs, crossing_car, decel_reference

P, CFG = VehicleParams(), MPCConfig()


def _run(mode, t_cross, x_path, y0, steps=130):
    mpc = BicycleMPC(P, dataclasses.replace(CFG, obstacle_rows=mode))
    out = closed_loop_obs(
        mpc, decel_reference, crossing_car(t_cross, x_path), np.array([6.0, 0, 0, -9.0, y0, 0]), steps
    )
    so = np.array([r.slack_obstacle_max for r in out["results"]])
    cmd = np.array([r.control.delta for r in out["results"]])
    in_slack = so > 1e-3
    return (
        np.abs(cmd).max(),
        so.max(),
        np.abs(out["x"][:, 4] - y0).max(),
        np.abs(cmd[in_slack]).max(initial=0.0),
        in_slack.sum(),
    )


def test_legacy_rows_swerve_in_crossing_case():
    # the car crosses 2.5-3.5 s in, after the ego has passed the 4.35 m clearance point: the row is in slack and the
    # plan-side normal steers to full lock (G2 route 8 signature: |delta| 0.70 rad, held while stopped)
    delta, slack, dy, _, _ = _run("legacy", 3.0, 3.0, -0.05)
    assert delta > 0.69 and slack > 0.1 and dy > 0.3, (delta, slack, dy)


def test_spec_rows_lock_steering_while_the_yield_row_is_in_slack():
    n_slack = 0
    for t_cross, x_path, y0 in itertools.product((2.5, 3.0, 3.5), (3.0, 3.5, 4.0), (0.05, -0.05)):
        _, slack, _, delta_in_slack, n = _run("spec", t_cross, x_path, y0)
        n_slack += n
        assert delta_in_slack < 0.02, (
            t_cross,
            x_path,
            y0,
            delta_in_slack,
            slack,
        )  # steering locked while in slack
    assert n_slack > 0  # the sweep does put the yield row in slack


def test_legacy_normal_follows_previous_plan_side():
    obs = crossing_car(1.0, 4.0)
    node = 20  # the car is at y = 0 at t = 1.0 s = node 20
    car0 = obs(0.0)[0]  # constant-velocity extrapolation is from the observed (t = 0) state
    assert abs(car0.y + car0.vy * node * CFG.dt) < 1e-9
    ny = []
    for shift in (0.5, -0.5):
        x_bar = np.zeros((CFG.N + 1, 6))
        x_bar[:, 3] = 4.0 - 1.0  # ego CG just behind the car's path
        x_bar[:, 4] = shift
        H = obstacle_halfplanes(x_bar, [car0], P.length, P.width, CFG, CFG.dt)
        ny.append(-H[node - 1, 0, 1])  # n = -(a, b)
    assert ny[0] > 0 > ny[1]
