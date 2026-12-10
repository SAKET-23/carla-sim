"""Per-step LTV-MPC timing on LiteSim episodes: p50/p99 (ms) of each part of BicycleMPC.solve and of the whole step.
Parts: linearize (linearize_horizon), assemble (friction_rows + obstacle_halfplanes + QPBuilder.build, linearize excluded),
osqp (update + solve, OSQP's own timers), other (the remainder of solve). Prints a markdown table.
Pod: `uv run python scripts/time_mpc_step.py --backend both` (runs on the CPU, no GPU or CARLA needed)."""

import argparse
import functools
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
import hybrid_av.mpc.controller as ctl
from hybrid_av.mpc import qp as qpmod
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

EPISODES = (("nominal", 50000), ("wet_curve", 50001))
acc: dict[str, float] = {}


def _timed(name, fn):
    @functools.wraps(fn)
    def w(*a, **k):
        t = perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc[name] = acc.get(name, 0.0) + perf_counter() - t

    return w


def run(family, seed, ticks, compiled):
    params, lm = VehicleParams(), LongitudinalMap()
    cfg = MPCConfig(compiled_assembly=compiled)
    sim, st, src = LiteSim(params, lm), AutonomyStack(params, lm, cfg, ReferenceConfig()), ExpertPolicy()
    obs = sim.reset(make_scenario(family, seed))
    st.reset(sim.route())
    rows, cmds = [], []
    mpc = st.mpc
    for k in range(ticks):
        f = st.features(obs)
        if k % 2 == 0:
            a = src(f.z, f)
        acc.clear()
        out = st.act(obs, a, f)
        if "solve" in acc:
            osq = sum(mpc.osqp_times)
            lin, asm = acc.get("lin", 0.0), acc.get("asm", 0.0)
            rows.append((lin, asm, osq, acc["solve"] - lin - asm - osq, acc["solve"]))
        cmds.append([out.command.steer, out.command.throttle, out.command.brake])
        obs, _ = sim.step(out.command)
    return np.array(rows) * 1e3, np.array(cmds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticks", type=int, default=400)
    ap.add_argument("--backend", choices=["python", "compiled", "both"], default="both")
    ap.add_argument("--out", type=Path, help="write the table here")
    a = ap.parse_args()
    ctl.linearize_horizon = _timed("lin", ctl.linearize_horizon)
    ctl.native.linearize_horizon = _timed("lin", ctl.native.linearize_horizon)
    ctl.friction_rows = _timed("asm", ctl.friction_rows)
    ctl.obstacle_halfplanes = _timed("asm", ctl.obstacle_halfplanes)
    qpmod.QPBuilder.build = _timed("asm", qpmod.QPBuilder.build)
    BicycleMPC.solve = _timed("solve", BicycleMPC.solve)
    lines = [
        f"{platform.platform()}, {platform.processor() or platform.machine()}, python {platform.python_version()}",
        "",
    ]
    lines += ["| backend | episode | part | p50 ms | p99 ms |", "|---|---|---|---|---|"]
    if a.backend != "python":
        ctl.native.build()  # the controller never compiles on its own (mpc/native.load)
    for be in ("python", "compiled") if a.backend == "both" else (a.backend,):
        for fam, seed in EPISODES:
            r, _ = run(fam, seed, a.ticks, be == "compiled")
            for i, n in enumerate(("linearize", "assemble", "osqp", "other", "total step")):
                lines.append(
                    f"| {be} | {fam} {seed} | {n} | {np.percentile(r[:, i], 50):.3f} | {np.percentile(r[:, i], 99):.3f} |"
                )
    print("\n".join(lines))
    if a.out:
        a.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
