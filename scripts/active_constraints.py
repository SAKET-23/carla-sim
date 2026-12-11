"""How often are the MPC constraints active? LiteSim, shipped base policy, dev seeds; writes results/control/active_constraints[_nmpc].{json,png}.

--controller nmpc needs acados (Linux box or container); the default ltv runs anywhere."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hybrid_av.eval.runner import run_episode
from hybrid_av.eval.seeds import guard_seeds
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.mpc.qp import DIAG_FAMILIES
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy
from hybrid_av.policy.network import TorchPolicySource
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

FAMILIES = (
    "nominal",
    "wet_curve",
    "friction_drop",
    "lead_hard_brake",
    "cut_in",
    "merge_deadlock",
    "stopped_vehicle",
)
SLACK_EPS = 1e-3
COLS = ("mpc_status", "slack_f", "slack_o", "fb_level", "aeb", "mpc_iter", "mpc_hit_cap")
COLS += tuple(f"mpc_{a}_{f}" for a in ("act", "dual") for f in DIAG_FAMILIES)


def _one(task):
    family, seed, policy, controller, save_traces = task
    p, lm = VehicleParams(), LongitudinalMap()
    stack = AutonomyStack(p, lm, MPCConfig(), ReferenceConfig(), safety=True, controller=controller)
    stack.mpc.diagnostics = True
    src = TorchPolicySource(load_policy(Path(policy))[0])
    r = run_episode(LiteSim(p, lm), make_scenario(family, seed, None), stack, src)
    if save_traces:
        np.savez(Path(save_traces) / f"{family}_{seed}.npz", **r.trace)
    return family, seed, {c: r.trace[c] for c in COLS}, r.route_completion


def _pct(x):
    return float(100 * np.mean(x))


def summarise(cols: dict[str, np.ndarray], max_iter: int) -> dict:
    out = {"steps": len(cols["mpc_iter"])}
    for kind in ("act", "dual"):
        n = np.stack([cols[f"mpc_{kind}_{f}"] for f in DIAG_FAMILIES])
        out[kind] = {"any": _pct(n.sum(0) > 0), **{f: _pct(n[i] > 0) for i, f in enumerate(DIAG_FAMILIES)}}
        out[kind]["rows_per_step"] = float(n.sum(0).mean())
    it = cols["mpc_iter"]
    out["iter"] = {"median": float(np.median(it)), "p99": float(np.percentile(it, 99)), "max": int(it.max()),
                   "pct_first_check": _pct(it <= 25), "pct_cap": _pct(it >= max_iter)}  # fmt: skip
    out["pct_slack"] = _pct((cols["slack_f"] > SLACK_EPS) | (cols["slack_o"] > SLACK_EPS))
    out["pct_slack_f"], out["pct_slack_o"] = (
        _pct(cols["slack_f"] > SLACK_EPS),
        _pct(cols["slack_o"] > SLACK_EPS),
    )
    out["mpc_fallback_steps"] = int(np.isin(cols["mpc_status"], (2, 3)).sum())
    out["mpc_hold_steps"] = int((cols["mpc_status"] == 4).sum())
    out["fb_level_steps"] = int((cols["fb_level"] > 0).sum())
    out["aeb_steps"] = int(cols["aeb"].sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default="results/litesim/heldout/policies/base_policy.pt")
    ap.add_argument("--seeds", type=int, nargs=2, default=(50000, 50020), help="first, last+1")
    ap.add_argument("--controller", choices=("ltv", "nmpc"), default="ltv")
    ap.add_argument("--out", type=Path, help="default results/control/active_constraints[_nmpc]")
    ap.add_argument(
        "--save-traces", type=Path, help="also write each episode's full trace (for make_video.py --litesim)"
    )
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out = a.out or Path("results/control/active_constraints" + ("_nmpc" if a.controller == "nmpc" else ""))
    seeds = range(*a.seeds)
    guard_seeds(seeds, heldout_ok=False)
    if a.save_traces:
        a.save_traces.mkdir(parents=True, exist_ok=True)
    tasks = [(f, s, a.policy, a.controller, a.save_traces) for f in FAMILIES for s in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, tasks))
    # NMPC: RTI does one QP per tick, so "at cap" is never true; max_iter is HPIPM's own limit, not set here
    max_iter = MPCConfig().max_iter if a.controller == "ltv" else 10**9
    out = {
        "controller": a.controller,
        "policy": a.policy,
        "seeds": list(a.seeds),
        "max_iter": max_iter,
        "scenarios": {},
    }
    for f in FAMILIES:
        rows = [r for r in res if r[0] == f]
        cols = {c: np.concatenate([r[2][c] for r in rows]) for c in COLS}
        out["scenarios"][f] = {**summarise(cols, max_iter), "episodes": len(rows),
                               "completed": int(sum(r[3] >= 1.0 for r in rows))}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / (len(DIAG_FAMILIES) + 1)
    for i, k in enumerate(("any", *DIAG_FAMILIES)):
        ax.bar(
            np.arange(len(FAMILIES)) + i * w, [out["scenarios"][f]["act"][k] for f in FAMILIES], w, label=k
        )
    ax.set_xticks(np.arange(len(FAMILIES)) + 3 * w, FAMILIES, rotation=20)
    ax.set_ylabel("% of MPC steps with >= 1 active row")
    ax.set_title(f"{a.controller.upper()} active constraints by family (LiteSim, dev seeds)")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
