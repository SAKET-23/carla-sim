"""Run a scenario family through the real stack in LiteSim (ExpertPolicy) and report swerve metrics per seed."""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def run_seed(args: tuple[str, int, str]) -> dict:
    family, seed, mpc_config = args
    params, lm = VehicleParams(), LongitudinalMap()
    sim = LiteSim(params, lm)
    try:
        res = run_episode(
            sim,
            make_scenario(family, seed),
            AutonomyStack(params, lm, load_dataclass(MPCConfig, mpc_config), ReferenceConfig()),
            ExpertPolicy(),
        )
    finally:
        sim.close()
    tr = res.trace
    dist = np.hypot(tr["obj_dx"], tr["obj_dy"])  # nearest object within 40 m, nan if none
    return {
        "seed": seed,
        "max_lateral_deviation": float(np.abs(tr["cross_track"]).max()),
        "min_distance_to_object": float(np.nanmin(dist)) if np.isfinite(dist).any() else None,
        "collisions": sum(v for k, v in res.infractions.items() if k.startswith("collision")),
        "slack_obstacle_max": float(tr["slack_o"].max()),
        "driving_score": res.driving_score,
        "cross_track_rmse": res.cross_track_rmse,
        "route_completion": res.route_completion,
    }


def parse_seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="cross_red")
    ap.add_argument("--seeds", default="0-49", help="N or LO-HI (inclusive)")
    ap.add_argument("--mpc-config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    jobs = [(a.family, s, str(a.mpc_config)) for s in parse_seeds(a.seeds)]
    if a.workers > 1 and len(jobs) > 1:
        with Pool(a.workers) as pool:
            rows = pool.map(run_seed, jobs)
    else:
        rows = [run_seed(j) for j in jobs]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    summary = {
        "n": len(rows),
        "max_lateral_deviation": float(col("max_lateral_deviation").max()),
        "collisions": int(col("collisions").sum()),
        "driving_score_mean": float(col("driving_score").mean()),
        "cross_track_rmse_mean": float(col("cross_track_rmse").mean()),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {"family": a.family, "mpc_config": str(a.mpc_config), "summary": summary, "rows": rows}, indent=1
        )
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
