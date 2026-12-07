"""Run a scenario family through the real stack in LiteSim (ExpertPolicy) and report swerve metrics per seed.

`--variant` runs a named stack configuration (X2 A11, P3-E4): A frenet planner with plan-decided rows, B = A + corridor
rows, C = B + CBF rows (gamma 0.3), D = route mode with legacy rows and a 100x obstacle slack weight (the control), R =
route mode as published (default.yaml), F = frenet as shipped (frenet.yaml). Variants add per-seed fields (stop gap, peak
decel, QP statuses, solve time, tracking error to the reference, steering during yield-row slack).
`--family stopped_car` is the A2 single-lane stopped car (30/50/70 km/h x mu 1.0/0.35 by seed).
`--video-dir` renders the worst and the median seed of the sweep (BEV video from the LiteSim trace)."""

import argparse
import dataclasses
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # tests.mpc.swerve_cases (stopped_car) lives under the repo root
sys.path.insert(0, str(ROOT / "scripts"))  # make_video

from hybrid_av.config import load_dataclass
from hybrid_av.eval.metrics import steady_state_mask
from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

KMH = 1 / 3.6
SLACK_EPS = 1e-3  # m, a slack variable above this counts as slack
SLACK_STEER_RAD, YIELD_SLACK_M = (
    0.05,
    0.3,
)  # P3-E4: no tick with |delta| above this while a yield row is in slack
VARIANTS = {  # name: (planner, MPC config file, MPCConfig overrides)
    "A": ("frenet", "frenet.yaml", {"use_corridor": False, "cbf_gamma": 0.0}),
    "B": ("frenet", "frenet.yaml", {"use_corridor": True, "cbf_gamma": 0.0}),
    "C": ("frenet", "frenet.yaml", {"use_corridor": True, "cbf_gamma": 0.3}),
    "D": ("route", "default.yaml", {"w_slack_obstacle": 1e7}),
    "R": ("route", "default.yaml", {}),
    "F": ("frenet", "frenet.yaml", {}),
    "F20": ("frenet", "frenet.yaml", {}),  # F with the planner at 20 Hz (P3-E6)
}


class TrackedStack(AutonomyStack):
    """Records the ego's lateral distance to the MPC reference each tick (cross-track to the trajectory, P3-E6)."""

    def reset(self, route, lanes=(0, 0)):
        super().reset(route, lanes)
        self.track_err: list[float] = []
        self.slack_c: list[float] = []

    def act(self, obs, action, features=None):
        out = super().act(obs, action, features)
        r = (
            out.reference
        )  # lateral distance to the line through the first two nodes (node 0 is one step ahead of the ego)
        c, sn = r.x[1] - r.x[0], r.y[1] - r.y[0]
        self.track_err.append(
            float(abs(-(obs.ego.x - r.x[0]) * sn + (obs.ego.y - r.y[0]) * c) / max(np.hypot(c, sn), 1e-9))
        )
        self.slack_c.append(out.mpc.slack_corridor_max)
        return out


NARROW_EDGE = (1.9, 2.1, 2.4, 2.7)  # lateral position of the parked car's centre, by seed % 4 (P3-E8)


def scenario_for(family: str, seed: int):
    if family == "narrow":  # P3-E8: 3.0 m lane, a car parked with its centre 1.9-2.7 m off the lane centre
        from hybrid_av.planning.route import RouteBuilder
        from hybrid_av.sim.base import Scenario, ScriptedActor
        from hybrid_av.types import ObjectClass

        s = 40.0 + 10.0 * np.random.default_rng(seed).random()
        car = ScriptedActor(
            1, ObjectClass.CAR, "parked",
            {"s": s, "lateral": NARROW_EDGE[seed % 4], "length": 4.7, "width": 1.9},
        )  # fmt: skip
        return Scenario(
            "narrow", seed, RouteBuilder.straight(200.0, 8.33, 3.0), None, (), 1.0, (car,), (), (), 60.0, 4.0, 0.0
        )  # fmt: skip
    if family == "stopped_car":
        from tests.mpc.swerve_cases import stopped_car

        return stopped_car((30, 50, 70)[seed % 3] * KMH, (1.0, 0.35)[seed // 3 % 2], seed)
    return make_scenario(family, seed)


def run_seed(args: tuple) -> dict:
    family, seed, mpc_config, variant, planner, lattice_config, video, overrides, lat_over = args
    extras = variant is not None
    if variant:
        planner, cfg_file, overrides = VARIANTS[variant]
        mpc_config = str(ROOT / "configs/mpc" / cfg_file)
    params, lm = VehicleParams(), LongitudinalMap()
    lattice_config = lattice_config or (
        ROOT / "configs/planning/frenet.yaml" if planner == "frenet" else None
    )
    lat = load_dataclass(LatticeConfig, lattice_config, lat_over) if lattice_config else None
    sim, sc = LiteSim(params, lm), scenario_for(family, seed)
    stack = TrackedStack(
        params, lm, load_dataclass(MPCConfig, mpc_config, overrides), ReferenceConfig(), planner, lat
    )
    if variant == "F20":
        stack.plan_every = 1
    try:
        res = run_episode(sim, sc, stack, ExpertPolicy())
    finally:
        sim.close()
    tr = res.trace
    dist = np.hypot(tr["obj_dx"], tr["obj_dy"])  # nearest object within 40 m, nan if none
    row = {
        "seed": seed,
        "max_lateral_deviation": float(np.abs(tr["cross_track"]).max()),
        "min_distance_to_object": float(np.nanmin(dist)) if np.isfinite(dist).any() else None,
        "collisions": sum(v for k, v in res.infractions.items() if k.startswith("collision")),
        "slack_obstacle_max": float(tr["slack_o"].max()),
        "driving_score": res.driving_score,
        "cross_track_rmse": res.cross_track_rmse,
        "route_completion": res.route_completion,
    }
    if extras:
        gap = None
        if family == "stopped_car":
            car = sc.actors[0].params
            gap = float(car["s"] - car["length"] / 2 - (tr["x"][-1] + stack.params.a + 0.5))
        ss = steady_state_mask(tr, sc)
        slack_steer = (tr["slack_o"] > YIELD_SLACK_M) & (np.abs(tr["delta"]) > SLACK_STEER_RAD)
        row.update(
            stop_gap=gap,
            peak_decel=float(-tr["ax"].min()),
            steer_jerk_rms=res.steering_jerk_rms,
            mpc_fallbacks=res.mpc_fallbacks,
            solve_ms_p50=res.mpc_solve_ms_p50,
            solve_ms_p99=res.mpc_solve_ms_p99,
            slack_steer_ticks=int(slack_steer.sum()),
            track_rmse=float(np.sqrt(np.mean(np.square(stack.track_err)))),
            track_rmse_ss=float(np.sqrt(np.mean(np.square(np.array(stack.track_err)[ss]))))
            if ss.any()
            else None,
            heading_rmse_deg=res.heading_rmse_deg,
            slack_corridor_share=float(np.mean(np.array(stack.slack_c) > SLACK_EPS)),
            slack_corridor_max=float(np.max(stack.slack_c)),
            duration=res.duration,
        )
    if video:
        row["video"] = render(video, family, seed, tr, res)
    return row


def render(video_dir: Path, family: str, seed: int, trace: dict, res) -> str:
    import make_video

    d = video_dir / f"{family}_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "trace.npz", **trace)
    meta = {k: v for k, v in dataclasses.asdict(res).items() if k != "trace"}
    (d / "metrics.json").write_text(json.dumps(meta, default=float))
    out = video_dir / f"{family}_{seed}.mp4"
    make_video.main(["--litesim", str(d / "trace.npz"), "--out", str(out), "--last-png", str(d / "last.png")])
    return str(out)


def parse_seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def badness(r: dict) -> tuple:
    gap = r.get("stop_gap")
    return (r["collisions"], r["max_lateral_deviation"], -gap if gap is not None else 0.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--family", default="cross_red", choices=["cross_red", "nominal", "stopped_car", "narrow"]
    )
    ap.add_argument("--seeds", default="0-49", help="N or LO-HI (inclusive)")
    ap.add_argument("--mpc-config", type=Path)
    ap.add_argument("--planner", choices=["route", "frenet"], default="route")
    ap.add_argument("--lattice-config", type=Path, help="LatticeConfig YAML (frenet mode)")
    ap.add_argument("--lattice-override", default="{}", help="JSON LatticeConfig overrides")
    ap.add_argument(
        "--variant", choices=sorted(VARIANTS), help="named configuration; sets planner and MPC config"
    )
    ap.add_argument("--mpc-override", default="{}", help="JSON MPCConfig overrides (without --variant)")
    ap.add_argument("--video-dir", type=Path, help="render the worst and the median seed here")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    if not (a.variant or a.mpc_config):
        ap.error("--mpc-config or --variant is required")
    over, lat_over = json.loads(a.mpc_override), json.loads(a.lattice_override)
    job = lambda s, video=None: (
        a.family, s, str(a.mpc_config), a.variant, a.planner, a.lattice_config, video, over, lat_over
    )  # fmt: skip
    jobs = [job(s) for s in parse_seeds(a.seeds)]
    if a.workers > 1 and len(jobs) > 1:
        with Pool(a.workers) as pool:
            rows = pool.map(run_seed, jobs)
    else:
        rows = [run_seed(j) for j in jobs]
    if a.video_dir:  # rerun two seeds in this process with video on (deterministic: same rows)
        by = sorted(rows, key=badness)
        for tag, r in (("worst", by[-1]), ("typical", by[len(by) // 2])):
            r["video"] = run_seed(job(r["seed"], a.video_dir))["video"]
            r["video_tag"] = tag
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    summary = {
        "n": len(rows),
        "max_lateral_deviation": float(col("max_lateral_deviation").max()),
        "collisions": int(col("collisions").sum()),
        "driving_score_mean": float(col("driving_score").mean()),
        "cross_track_rmse_mean": float(col("cross_track_rmse").mean()),
    }
    if a.variant:
        for k in (
            "peak_decel",
            "steer_jerk_rms",
            "track_rmse",
            "heading_rmse_deg",
            "duration",
            "slack_corridor_share",
        ):
            summary[f"{k}_mean"] = float(col(k).mean())
        ss = [r["track_rmse_ss"] for r in rows if r["track_rmse_ss"] is not None]
        summary["track_rmse_ss_mean"] = float(np.mean(ss)) if ss else None
        summary["slack_corridor_max"] = float(col("slack_corridor_max").max())
        summary["route_completion_mean"] = float(col("route_completion").mean())
        summary["mpc_fallbacks"] = int(col("mpc_fallbacks").sum())
        summary["solve_ms_p50_median"] = float(np.median(col("solve_ms_p50")))
        summary["solve_ms_p99_max"] = float(col("solve_ms_p99").max())
        summary["slack_steer_ticks"] = int(col("slack_steer_ticks").sum())
        if a.family == "stopped_car":
            summary["stop_gap_min"] = float(col("stop_gap").min())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"family": a.family, "variant": a.variant, "planner": a.planner, "mpc_config": str(a.mpc_config)}
    a.out.write_text(json.dumps({**meta, "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
