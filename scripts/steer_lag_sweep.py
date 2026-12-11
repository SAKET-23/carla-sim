"""F4: does an unmodelled steering-actuator lag (LiteSim steer_tau) cause the CARLA steering oscillation?

Nominal LiteSim episodes, LTV (and NMPC via IPOPT if casadi imports), per plant tau; writes results/control/steer_lag_sweep.md.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

from hybrid_av.eval.metrics import steady_state_mask, steady_state_metrics
from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import Control
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import TyreParams, VehicleParams

ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)


def episode(controller: str, plant_tau: float, model_tau: float, seed: int, ticks: int | None):
    from hybrid_av.config import load_dataclass

    params, lm = VehicleParams(), LongitudinalMap()
    sim = LiteSim(params, lm, steer_tau=plant_tau)
    sc = make_scenario("nominal", seed)
    nm = load_dataclass(NMPCConfig, ROOT / "configs/mpc/nmpc.yaml") if controller == "nmpc" else None
    if nm:
        nm = dataclasses.replace(nm, steer_tau=model_tau)
    mpc = MPCConfig(N=nm.N, dt=nm.dt, steer_tau=model_tau) if nm else MPCConfig(steer_tau=model_tau)  # the NMPC's grid
    stack = AutonomyStack(params, lm, mpc, ReferenceConfig(), "route", None)
    if nm:  # built as LTV and swapped: the stack would construct the acados solver, which is not on the Mac
        stack.mpc = BicycleNMPC(params, TyreParams(), nm, backend="ipopt")
    if ticks:
        sc = dataclasses.replace(sc, time_limit=ticks * sim.dt)
    res = run_episode(sim, sc, stack, ConstantAction())
    tr, dt = res.trace, sim.dt
    m = steady_state_metrics(tr, sc, dt)
    keep = steady_state_mask(tr, sc, dt)
    d = tr["delta"][keep]
    f = np.fft.rfftfreq(len(d), dt)
    amp = np.abs(np.fft.rfft(d - d.mean()))
    hi = f > 1.0
    d2 = np.diff(d, 2)  # second difference flattens the slow manoeuvre, so a 6-10 Hz oscillation shows as the peak
    f2 = np.fft.rfftfreq(len(d2), dt)
    a2 = np.abs(np.fft.rfft(d2 - d2.mean()))
    return {
        "jerk": m["steering_jerk_rms_ss"], "ct": m["cross_track_rmse_ss"], "head": m["heading_rmse_deg_ss"],
        "f": float(f[hi][np.argmax(amp[hi])]) if hi.any() and len(d) > 8 else float("nan"),
        "f2": float(f2[1:][np.argmax(a2[1:])]) if len(d2) > 8 else float("nan"),
        "jm": _jerk(tr["delta_meas"][keep], dt),
        "completion": res.route_completion, "n": int(keep.sum()),
    }  # fmt: skip


def _jerk(d, dt):  # same pooling as the repo metric needs masks; the kept steps are almost contiguous (t >= 5 s)
    j = np.diff(d, n=3) / dt**3
    return float(np.sqrt(np.mean(j**2)))


def row(controller, plant_tau, model_tau, seeds, ticks):
    rs = [episode(controller, plant_tau, model_tau, s, ticks) for s in seeds]
    g = lambda k: float(np.nanmean([r[k] for r in rs]))  # noqa: E731
    return f"| {controller} | {plant_tau} | {model_tau} | {g('jerk'):.2f} | {g('ct'):.3f} | {g('head'):.2f} | {g('f'):.1f} | {g('f2'):.1f} | {g('jm'):.2f} | {g('completion'):.2f} |"


HEAD = (
    "| ctrl | plant tau s | model tau s | steer jerk RMS rad/s^3 | cross-track RMSE m | heading RMSE deg | steer FFT peak >1 Hz, Hz | 2nd-difference peak, Hz | jerk RMS of measured wheel angle | route completion |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)


def plot(md: Path) -> None:
    """results/control/steer_lag_sweep.png from the table: jerk of the controller output vs plant tau."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [[c.strip() for c in ln.strip("|\n").split("|")] for ln in md.read_text().splitlines() if ln.startswith("| ltv") or ln.startswith("| nmpc")]
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, col in (("ltv", "C0"), ("nmpc", "C1")):
        for label, ls, keep in (("model lag 0", "--", lambda r: float(r[2]) == 0.0), ("model lag = plant lag", "-", lambda r: float(r[2]) in (0.0, float(r[1])))):
            pts = sorted((float(r[1]), float(r[3])) for r in rows if r[0] == c and keep(r) and (label != "model lag = plant lag" or float(r[1]) == float(r[2]) or float(r[1]) == 0.0))
            if pts:
                ax.plot(*zip(*pts), ls, color=col, marker="o", label=f"{c}, {label}")
    ax.axhline(26, color="gray", lw=0.8)
    ax.text(0.01, 27, "CARLA, NMPC (about 26)", color="gray", fontsize=8)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.text(0.01, 0.55, "bar 0.5", color="gray", fontsize=8)
    ax.set(xlabel="plant steering lag tau, s", ylabel="steering jerk RMS, rad/s^3", yscale="log", title="LiteSim nominal, steering lag sweep")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(md.with_suffix(".png"), dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controllers", default="ltv,nmpc")
    ap.add_argument("--seeds", default="50003,50011", help="nominal routes whose tau=0 jerk is benign (about 1): most nominal seeds contain a hard corner that dominates jerk at any tau")
    ap.add_argument("--ticks", type=int, help="cap each episode (default: scenario time limit)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/control/steer_lag_sweep.md")
    ap.add_argument("--plot", action="store_true", help="only draw the figure from an existing --out table")
    a = ap.parse_args()
    if a.plot:
        return plot(a.out)
    seeds = [int(s) for s in a.seeds.split(",")]
    ctrls = a.controllers.split(",")
    if "nmpc" in ctrls:
        try:
            import casadi  # noqa: F401
        except ImportError:
            print("casadi missing: LTV only", file=sys.stderr)
            ctrls.remove("nmpc")
    lines = [HEAD]
    for c in ctrls:
        for t in TAUS:
            lines.append(row(c, t, 0.0, seeds, a.ticks))
            print(lines[-1], flush=True)
        for t in TAUS[1:]:  # model lag = plant lag
            lines.append(row(c, t, t, seeds, a.ticks))
            print(lines[-1], flush=True)
        for m in (0.10, 0.20):  # mismatch: plant 0.15
            lines.append(row(c, 0.15, m, seeds, a.ticks))
            print(lines[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(f"Seeds {seeds}, nominal LiteSim, steady-state metrics (t >= 5 s, no junction windows).\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
