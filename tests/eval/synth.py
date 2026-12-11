"""Synthetic benchmark directory in the layout make_report reads (rows.csv, traces/, policies/, edits/)."""

import csv
import json

import numpy as np

from hybrid_av.eval.runner import POLICY_PERIOD  # noqa: F401  (layout reference)
from hybrid_av.policy.io import save_policy
from hybrid_av.policy.network import CompactPolicy

METHODS = ["M0", "M1"] + [f"{m}_{f}" for m in ("M3", "M4", "M5", "M6a") for f in ("wet", "merge")]
FAMILIES = ["nominal", "wet_curve", "merge_deadlock"]


def make_bench(d, n_seeds=12):
    rng = np.random.default_rng(0)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for mi, m in enumerate(METHODS):
        for fam in FAMILIES:
            for s in range(60000, 60000 + n_seeds):
                ok = float(rng.random() < (0.9 if fam == "nominal" else 0.3 + 0.1 * mi))
                rows.append({
                    "method": m, "family": fam, "seed": s, "driving_score": 60 + 40 * ok + rng.normal(),
                    "route_completion": ok, "complete": ok, "failed": 1 - ok, "collisions": 0,
                    "max_lat_accel_ratio": 0.8 + 0.4 * (1 - ok), "slack_friction_steps": 0, "deadlock": 0,
                    "duration": 30 + 20 * rng.random(), "crashed": 0, "sat_target_curvature": 0.0,
                    "cross_track_rmse": 0.1, "km": 1.0,
                })  # fmt: skip
    with open(d / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "traces").mkdir(exist_ok=True)
    for m in METHODS:
        for fam in FAMILIES:
            for s in range(60000, 60003):
                T = 120
                v = np.linspace(2, 12, T) + rng.normal(0, 0.1, T)
                z = np.clip(rng.normal(0, 0.5, (T, 24)), -1, 1).astype(np.float32)
                z[:, 20] = np.linspace(-1, 1, T)
                np.savez(d / "traces" / f"{m}__{fam}__{s}.npz", t=np.arange(T) * 0.05, x=np.linspace(0, 100, T), y=rng.normal(0, 1, T).cumsum() * 0.1, vx=v, r=rng.normal(0, 0.05, T), mu_true=np.where(np.arange(T) > 60, 0.3, 1.0), route_s=np.linspace(0, 100, T), solve_ms=rng.uniform(2, 10, T), mpc_status=np.zeros(T, np.int8), z=z)  # fmt: skip
    (d / "policies").mkdir(exist_ok=True)
    for name in ("M0", "M3_wet"):
        p = CompactPolicy()
        if name == "M3_wet":
            p.fc2.weight.data[3, :5] += 0.1
        save_policy(p, d / "policies" / f"{name}.pt", {})
    (d / "edits" / "M3_edited_wet").mkdir(parents=True, exist_ok=True)
    (d / "edits/M3_edited_wet/summary.json").write_text(json.dumps({
        "accepted": True, "iterations": 2, "usage": {"input_tokens": 1000, "output_tokens": 200},
        "env_steps": {"gates": 4000, "rollouts": 1000},
        "diff": {"n_changed": 5, "fraction_changed": 5 / 5955, "l2_delta": 0.22, "max_abs_delta": 0.1,
                 "per_tensor": {"fc2.weight": 5}},
    }))  # fmt: skip
