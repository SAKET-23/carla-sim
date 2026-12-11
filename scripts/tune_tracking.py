"""MPC tracking quality in LiteSim: heading RMS, cross-track RMSE and steering jerk RMS per route.

Route k is the traffic-free `nominal` scenario of seed k: a proxy, not RouteBuilder routes with the curvature profile
of carla_routes.yaml routes 0-4, so it does not speak to G2 issue 4 (CARLA route 3); Task B4 re-measures on real routes, driven by ConstantAction. Metrics are steady-state (eval/metrics.py).
`--sweep` adds the w_psi x R_delta[0] grid on top of --config and picks the setting with the smallest worst-route
heading RMS whose jerk is not worse than --default's on any route and whose cross-track stays below 0.12 m."""

import argparse
import dataclasses
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # make_video

import make_video

from hybrid_av.config import load_dataclass
from hybrid_av.eval.metrics import heading_rmse_deg, steady_state_mask, steady_state_metrics
from hybrid_av.eval.runner import run_episode
from hybrid_av.geometry import wrap_angle
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

W_PSI, R_DELTA0 = (10, 20, 40), (50, 100, 200)
CROSS_TRACK_BAR = 0.12  # m


def run_route(job: tuple) -> dict:
    config, overrides, route, time_limit, video_dir = job
    params, lm = VehicleParams(), LongitudinalMap()
    sc = make_scenario("nominal", route, {"traffic": False})
    if time_limit:
        sc = dataclasses.replace(sc, time_limit=time_limit)
    sim = LiteSim(params, lm)
    try:
        cfg = load_dataclass(MPCConfig, config, overrides)
        res = run_episode(sim, sc, AutonomyStack(params, lm, cfg, ReferenceConfig()), ConstantAction())
        route_obj = sim.route()
    finally:
        sim.close()
    tr = res.trace
    m = steady_state_metrics(tr, sc, cfg.dt)
    # reported only: heading plus body sideslip against the tangent at the projected s
    course = wrap_angle(
        tr["psi"] + np.arctan2(tr["vy"], tr["vx"]) - np.interp(tr["route_s"], route_obj.s, route_obj.psi)
    )
    ss = steady_state_mask(tr, sc, cfg.dt)
    if video_dir:
        d = Path(video_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"route{route}.npz", **res.trace)
        (d / f"route{route}.json").write_text(
            json.dumps({"infractions": res.infractions, "route_completion": res.route_completion})
        )
        make_video.main(
            [
                "--litesim",
                str(d / f"route{route}.npz"),
                "--out",
                str(d / f"route{route}.mp4"),
                "--last-png",
                str(d / f"route{route}.png"),
            ]
        )
    return {
        "route": route,
        "heading_rmse_deg": m["heading_rmse_deg_ss"],
        "cross_track_rmse": m["cross_track_rmse_ss"],
        "steering_jerk_rms": m["steering_jerk_rms_ss"],
        "fallback_ticks": int(np.isin(res.trace["mpc_status"], (2, 3)).sum()),
        "course_error_deg": heading_rmse_deg(course[ss]) if ss.any() else float("nan"),
        "route_completion": res.route_completion,
    }


def track(config, routes, overrides=None, time_limit=None, video_dir=None, workers=1) -> list[dict]:
    jobs = [(str(config), overrides or {}, r, time_limit, video_dir) for r in routes]
    if workers > 1 and len(jobs) > 1:
        with Pool(min(workers, len(jobs))) as pool:
            return pool.map(run_route, jobs)
    return [run_route(j) for j in jobs]


def sweep(config, routes, default_rows, workers) -> tuple[list[dict], dict | None]:
    table = []
    for w in W_PSI:
        for r in R_DELTA0:
            rows = track(config, routes, {"w_psi": float(w), "R_delta": [float(r), 1.0]}, workers=workers)
            table.append({
                "w_psi": w, "R_delta0": r, "routes": rows,
                "heading_max_deg": max(x["heading_rmse_deg"] for x in rows),
                "cross_track_max": max(x["cross_track_rmse"] for x in rows),
                "jerk_not_worse": all(x["steering_jerk_rms"] <= d["steering_jerk_rms"] for x, d in zip(rows, default_rows)),
            })  # fmt: skip
            t = table[-1]
            t["feasible"] = t["jerk_not_worse"] and t["cross_track_max"] < CROSS_TRACK_BAR
    ok = [t for t in table if t["feasible"]]
    return table, min(ok, key=lambda t: t["heading_max_deg"]) if ok else None


def parse_routes(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--routes", default="0-4", help="N or LO-HI (inclusive)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--default", type=Path, default=ROOT / "configs/mpc/default.yaml", help="jerk baseline")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--decision", default="", help="free text stored in the output")
    ap.add_argument("--time-limit", type=float, help="s, override the scenario time limit (tests)")
    ap.add_argument("--video-dir", type=Path, help="BEV video of every route of --config (untracked)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    routes = parse_routes(a.routes)
    out = {
        "config": str(a.config),
        "routes": track(a.config, routes, None, a.time_limit, a.video_dir, a.workers),
    }
    if a.sweep:
        out["default"] = track(a.default, routes, None, a.time_limit, None, a.workers)
        out["sweep"], out["chosen"] = sweep(a.config, routes, out["default"], a.workers)
    if a.decision:
        out["decision"] = a.decision
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["routes"]))


if __name__ == "__main__":
    main()
