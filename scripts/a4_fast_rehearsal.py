"""LiteSim rehearsal of the CARLA wet_curve_fast design (A4): LiteSim wet_curve at limit 13.89 m/s, grip 0.35, entry speed
drawn as np.random.default_rng(seed).uniform(12, 14); base / edited / random-edit policies, LTV-MPC + safety layer.
Writes results/carla/transfer/a4_fast_rehearsal.md and one trace.npz per episode under --traces."""

import argparse
import dataclasses
from pathlib import Path

import numpy as np

from hybrid_av.eval.metrics import ood_failed
from hybrid_av.eval.runner import run_episode
from hybrid_av.eval.stats import mcnemar_exact
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy
from hybrid_av.policy.network import TorchPolicySource
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

D = Path("results/litesim/heldout/policies")
POLICIES = {"base": D / "base_policy.pt", "edited": D / "edited_wet.pt", "random": D / "random_edit_wet.pt"}


def fast_scenario(seed):
    sc = make_scenario("wet_curve", seed, {"mu": [0.35, 0.35]})  # speed_limit is already 13.89
    return dataclasses.replace(sc, ego_start_speed=float(np.random.default_rng(seed).uniform(12, 14)))


def report(seeds, fail):
    ok = {k: [not f for f in v] for k, v in fail.items()}
    lines = [
        "# A4 wet_curve_fast: LiteSim rehearsal",
        "",
        "This is the LiteSim rehearsal of the CARLA design, not the CARLA result.",
        "",
        "LiteSim wet_curve, speed limit 13.89 m/s, grip mu 0.35, entry speed np.random.default_rng(seed).uniform(12, 14),",
        "LTV-MPC + safety layer, success = not ood_failed.",
        "",
        "| seed | " + " | ".join(fail) + " |",
        "|---|" + "---|" * len(fail),
    ]
    lines += [
        f"| {s} | " + " | ".join("FAIL" if fail[k][i] else "pass" for k in fail) + " |"
        for i, s in enumerate(seeds)
    ]
    lines += [""] + [f"- {k}: {sum(v)}/{len(v)} pass" for k, v in ok.items()]
    lines += [
        f"- McNemar exact, base vs edited: p = {mcnemar_exact(ok['base'], ok['edited']):.4g}",
        f"- McNemar exact, edited vs random: p = {mcnemar_exact(ok['edited'], ok['random']):.4g}",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="9930-9959")
    ap.add_argument("--traces", type=Path, default=Path("runs/a4_fast_rehearsal"))
    ap.add_argument("--out", type=Path, default=Path("results/carla/transfer/a4_fast_rehearsal.md"))
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    params, lm = VehicleParams(), LongitudinalMap()
    fail = {k: [] for k in POLICIES}
    for k, path in POLICIES.items():
        source = TorchPolicySource(load_policy(path)[0])
        for s in seeds:
            res = run_episode(
                LiteSim(params, lm),
                fast_scenario(s),
                AutonomyStack(params, lm, MPCConfig(), ReferenceConfig(), safety=True),
                source,
            )
            fail[k].append(bool(ood_failed(res, "wet_curve")))
            (a.traces / k).mkdir(parents=True, exist_ok=True)
            np.savez(a.traces / k / f"{s}.npz", **res.trace)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report(seeds, fail))
    print(a.out.read_text())


if __name__ == "__main__":
    main()
