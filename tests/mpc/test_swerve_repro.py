"""Reproduction of the G2 crossing-car swerve with legacy rows (control-1 C1-01).

RESULT (step 2, before the fix): the defect does NOT reproduce as step 1 specifies it. With the straight warm
start and the start at x = -9 m, none of the 18 swept cases exceeds max |y| = 0.03 m (slack_obstacle_max 0). The
feedback mechanism itself is confirmed by test_legacy_normal_follows_previous_plan_side. Extra evidence (start at
x = -7 m, i.e. the stop is too late for a comfortable reference, logged in runs/_swerve_repro.json under start_x -7):
max |y| up to 0.6 m (0.9 m with a -0.3 m lateral offset), but with slack 0 at that tick, so the plan's
"slack > 0 at the largest |y|" criterion is not met either. The fix proceeds as pure regression tests.
"""

import itertools
import json
from pathlib import Path

import numpy as np

from hybrid_av.mpc.constraints import obstacle_halfplanes
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.swerve_cases import closed_loop_obs, crossing_car, decel_reference

P, CFG = VehicleParams(), MPCConfig()
OUT = Path(__file__).parents[2] / "runs" / "_swerve_repro.json"  # runs/ is gitignored


def _sweep():
    rows = []
    for start_x, t_cross, x_path in itertools.product(
        (-9.0, -7.0), (0.6, 0.8, 1.0, 1.2, 1.5, 2.0), (3.0, 4.0, 5.0)
    ):
        out = closed_loop_obs(
            BicycleMPC(P, CFG),
            decel_reference,
            crossing_car(t_cross, x_path),
            np.array([6.0, 0, 0, start_x, 0, 0]),
            60,
        )
        y = out["x"][1:, 4]
        so = np.array([r.slack_obstacle_max for r in out["results"]])
        ang = [
            float(np.degrees(np.arctan2(h[0, 0, 0], h[0, 0, 1]))) if np.any(h[0, 0, :2]) else None
            for h in out["H"]
        ]
        k = int(np.argmax(np.abs(y)))
        rows.append(
            {
                "start_x": start_x, "t_cross": t_cross, "x_path": x_path, "max_abs_y": float(np.abs(y).max()),
                "slack_at_max_y": float(so[min(k, len(so) - 1)]), "max_abs_delta": float(np.abs(out["u"][:, 0]).max()),
                "normal_angle_deg_slot0_node1": ang,
            }
        )  # fmt: skip
    return rows


def test_legacy_normal_angle_log_written():
    rows = _sweep()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    assert len(rows) == 36
    for r in rows:
        assert {"max_abs_y", "slack_at_max_y", "max_abs_delta", "normal_angle_deg_slot0_node1"} <= set(r)
        assert len(r["normal_angle_deg_slot0_node1"]) == 60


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
