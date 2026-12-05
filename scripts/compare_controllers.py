"""Prints one table row per metrics JSON. Refuses to compare runs whose machine, timing settings or warm-up
discard differ (control-1 4.7: no p50 without p99, no mixed settings)."""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SAME = ("machine", "timing_settings", "discard")


def _timed_nmpc(cbf: str, gamma: float):
    """An acados NMPC on the nmpc.yaml config with the given CBF mode, recording every solve time (s) in `.times`."""
    sys.path.insert(0, str(ROOT))
    from hybrid_av.mpc.nmpc import BicycleNMPC
    from tests.mpc.test_nmpc_constraints import CFG, P, T

    m = BicycleNMPC(P, T, dataclasses.replace(CFG, cbf=cbf, cbf_gamma=gamma), backend="acados")
    m.times, solve = [], m.solve

    def timed(*a, **k):
        r = solve(*a, **k)
        m.times.append(r.solve_time)
        return r

    m.solve = timed
    return m


def _stats(m, out: dict) -> dict:
    t = np.array(m.times) * 1e3
    return {**out, "solve_p50_ms": float(np.percentile(t, 50)), "solve_p99_ms": float(np.percentile(t, 99))}


def _episode(m, sc):
    from hybrid_av.eval.runner import run_episode
    from hybrid_av.mpc.controller import MPCConfig
    from hybrid_av.planning.reference import ReferenceConfig
    from hybrid_av.rl.expert import ExpertPolicy
    from hybrid_av.sim.litesim.sim import LiteSim
    from hybrid_av.stack import AutonomyStack
    from hybrid_av.vehicle.actuation import LongitudinalMap
    from tests.mpc.test_nmpc_constraints import CFG, P

    sim = LiteSim(P, LongitudinalMap())
    stack = AutonomyStack(P, LongitudinalMap(), MPCConfig(N=CFG.N, obstacle_rows="spec"), ReferenceConfig())
    stack.mpc = m
    try:
        return run_episode(sim, sc, stack, ExpertPolicy())
    finally:
        sim.close()


def run_cutin_sweep(controller: str, ttc_s: float, gamma: float) -> dict:
    """LiteSim cut-in at `ttc_s`. controller: the NMPC `cbf` mode, "off" (spec rows alone) or "substitution"."""
    sys.path.insert(0, str(ROOT))
    from tests.mpc.test_nmpc_constraints import _cutin_scenario

    m = _timed_nmpc(controller, gamma)
    res = _episode(m, _cutin_scenario(ttc_s))
    tr = res.trace
    dist = np.hypot(tr["actors_xy"][:, 0, 0] - tr["x"], tr["actors_xy"][:, 0, 1] - tr["y"])
    col = sum(v for k, v in res.infractions.items() if k.startswith("collision"))
    return _stats(
        m, {"collisions": int(col), "min_dist_m": float(np.nanmin(dist)), "v_end": float(tr["vx"][-1])}
    )


def run_stopped_sweep(controller: str, gamma: float, v_kmh: float, mu: float) -> dict:
    sys.path.insert(0, str(ROOT))
    from tests.mpc.swerve_cases import CAR, stopped_car
    from tests.mpc.test_nmpc_constraints import KMH, P

    m, sc = _timed_nmpc(controller, gamma), stopped_car(v_kmh * KMH, mu, 0)
    tr = _episode(m, sc).trace
    gap = sc.actors[0].params["s"] - CAR[0] / 2 - (tr["x"][-1] + P.a + 0.5)
    return _stats(m, {"lat_max_m": float(np.abs(tr["y"]).max()), "end_gap_m": float(gap)})


def run_crossing_sweep(controller: str, gamma: float, t_cross: float, x_path: float) -> dict:
    sys.path.insert(0, str(ROOT))
    from hybrid_av.geometry import obb_overlap
    from tests.mpc.swerve_cases import crossing_car, decel_reference
    from tests.mpc.test_nmpc_constraints import CFG, P, _loop

    m, obs_fn = _timed_nmpc(controller, gamma), crossing_car(t_cross, x_path)
    xs, res = _loop(m, lambda e: decel_reference(e, N=CFG.N), obs_fn, [6.0, 0, 0, -9.0, 0, 0], 60)
    cars = [obs_fn(k * CFG.dt)[0] for k in range(len(xs))]
    hit = any(
        obb_overlap((x[3], x[4], x[5], P.length, P.width), (c.x, c.y, c.yaw, c.length, c.width))
        for x, c in zip(xs, cars)
    )
    dist = min(np.hypot(x[3] - c.x, x[4] - c.y) for x, c in zip(xs, cars))
    return _stats(m, {"collisions": int(hit), "lat_max_m": float(np.abs(xs[:, 4]).max()), "min_dist_m": float(dist),
                      "fallbacks": sum(r.status.startswith("fallback") for r in res)})  # fmt: skip


def cbf_compare(out: Path, gamma: float = 0.3) -> int:
    """N-06: spec rows alone ("off") against the substitution CBF on the A7 scenarios. A comparison, no pass bar."""
    table = {}
    for mode in ("off", "substitution"):
        table[mode] = {
            "crossing": {f"{t}_{x}": run_crossing_sweep(mode, gamma, t, x) for t, x in ((0.8, 4.0), (1.2, 4.0), (0.6, 3.0))},
            "stopped": {f"{v}kmh_mu{mu}": run_stopped_sweep(mode, gamma, v, mu) for v, mu in ((30, 1.0), (50, 1.0), (70, 0.35))},
            "cutin": {f"ttc{t}": run_cutin_sweep(mode, t, gamma) for t in (1.5, 1.0)},
        }  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gamma": gamma, "table": table}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["cbf"]:
        return cbf_compare(ROOT / "results/control/n06_cbf.json")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics", nargs=2, type=Path)
    runs = [json.loads(p.read_text()) for p in ap.parse_args(argv).metrics]
    for k in SAME:
        if runs[0].get(k) != runs[1].get(k):
            raise SystemExit(f"refusing to compare: '{k}' differs: {runs[0].get(k)} vs {runs[1].get(k)}")
    print(f"{'controller':<14}{'p50_ms':>9}{'p99_ms':>9}{'p999_ms':>9}{'max_ms':>9}{'soft':>6}{'hard':>6}")
    for r in runs:
        print(
            f"{r['controller']:<14}{r['p50_ms']:>9.2f}{r['p99_ms']:>9.2f}{r['p999_ms']:>9.2f}{r['max_ms']:>9.2f}"
            f"{r.get('soft_misses', '-'):>6}{r.get('hard_misses', '-'):>6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
