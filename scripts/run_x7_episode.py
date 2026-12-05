"""X7 A7: one supervised LiteSim episode with its media (trace, supervisor log, video, key-frame PNGs, plots).

  uv run python scripts/run_x7_episode.py --case in_lane --v0 25 --mu 0.3 --out runs/videos/x7_a7/in_lane_25_mu0.3
Cases: in_lane (L4, camera dropout at 1 s -> MRM, in-lane stop), pull_over (L4, mu 0.25 leaves the ODD without a
fault, frenet planner, shoulder lane on the right), takeover (L3, camera dropout, driver reaction --reaction s).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from hybrid_av.eval.supervised import jerk_aware_stop_distance, run_supervised_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.safety.fallback import FallbackConfig
from hybrid_av.safety.odd import OddMonitor
from hybrid_av.safety.supervisor import MRM_STATES, Supervisor, mrm_decel
from hybrid_av.sim.base import Scenario
from hybrid_av.sim.faults import FaultEvent
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_video", ROOT / "scripts/make_video.py")
mv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv)


def build(a):
    faults = () if a.case == "pull_over" else (FaultEvent("camera", "dropout", 1.0, None),)
    scn = Scenario(
        a.case, 0, RouteBuilder.straight(1000.0, a.lim or a.v0), None, (), a.mu, (), (), (), 90.0, a.v0, 0.0,
        lanes=(0, 1) if a.case == "pull_over" else (0, 0), faults=faults,
    )  # fmt: skip
    cfg = yaml.safe_load((ROOT / "configs/safety/supervisor.yaml").read_text())
    frenet = a.case == "pull_over"
    st = AutonomyStack(
        VehicleParams(),
        LongitudinalMap(),
        MPCConfig(),
        ReferenceConfig(),
        planner="frenet" if frenet else "route",
    )
    st.shoulder_lane = 0
    shoulder = (lambda e, p: None if e.y < -3.0 else 149.0) if frenet else None
    sup = Supervisor("l3" if a.case == "takeover" else "l4", {**cfg, "planner": "frenet" if frenet else "route"},
                     a.tor_s, shoulder)  # fmt: skip
    return scn, st, sup


def plots(r, out: Path, ideal: float | None) -> None:
    tr = r.episode.trace
    t = tr["t"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t, tr["vx"])
    ax[0].set_ylabel("speed (m/s)")
    ax[1].plot(t[1:], np.diff(tr["vx"]) / 0.05)
    ax[1].set_ylabel("acceleration (m/s2)")
    ax[2].plot(t, tr["cross_track"], label="cross-track")
    ax[2].plot(t, tr["y"], label="y")
    ax[2].set_ylabel("lateral (m)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend()
    i0 = next((2 * i for i, o in enumerate(r.states) if o.state in MRM_STATES), None)
    for a_ in ax:
        if i0 is not None:
            a_.axvline(t[i0], color="r", ls="--")
        a_.grid(alpha=0.3)
    ttl = (
        f"stop {r.stop_distance:.1f} m" + (f" (jerk-aware ideal {ideal:.1f})" if ideal else "")
        if r.stop_distance
        else ""
    )
    ax[0].set_title(f"{ttl}; red line = MRM start")
    fig.tight_layout()
    fig.savefig(out / "plots.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=("in_lane", "pull_over", "takeover"), default="in_lane")
    ap.add_argument("--v0", type=float, default=15.0)
    ap.add_argument("--mu", type=float, default=0.8)
    ap.add_argument(
        "--lim", type=float, help="route speed limit (default v0); above 25 leaves the ODD without a fault"
    )
    ap.add_argument("--reaction", type=float)
    ap.add_argument("--tor-s", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    scn, st, sup = build(a)
    odd = yaml.safe_load((ROOT / "configs/safety/odd.yaml").read_text())
    r = run_supervised_episode(
        LiteSim(VehicleParams(), LongitudinalMap()), scn, st, ConstantAction(), sup, ScriptedDriver(a.reaction),
        OddMonitor(odd), log_path=a.out / "sup.jsonl",
    )  # fmt: skip
    ep = r.episode
    np.savez(a.out / "trace.npz", **ep.trace)
    (a.out / "metrics.json").write_text(
        json.dumps({"infractions": ep.infractions, "deadlock": ep.deadlock, "duration": ep.duration})
    )
    a_mrm = mrm_decel("in_lane_stop", a.mu, sup.cfg, FallbackConfig())
    ideal = jerk_aware_stop_distance(a.v0, a_mrm) if a.case == "in_lane" else None  # D4 bar: 1.10 x this
    spec = a.v0**2 / (2 * a_mrm) if a.case == "in_lane" else None
    mv.main(["--litesim", str(a.out / "trace.npz"), "--out", str(a.out / "video.mp4"), "--supervisor-log",
             str(a.out / "sup.jsonl"), "--last-png", str(a.out / "frame_end.png")])  # fmt: skip
    tr = mv.with_final_row(np.load(a.out / "trace.npz"))
    log = mv.load_supervisor_log(a.out / "sup.jsonl")
    i0 = next((2 * i for i, o in enumerate(r.states) if o.state in MRM_STATES), 0)
    for name, i in (("start", 0), ("critical", min(i0 + 20, len(tr["t"]) - 1))):
        img = mv.with_supervisor_strip(mv.render_litesim_frame(tr, i), log[min(i // 2, len(log) - 1)])
        img.save(a.out / f"frame_{name}.png")
    plots(r, a.out, ideal)
    col = sum(v for k, v in ep.infractions.items() if k.startswith("collision"))
    print(json.dumps({
        "case": a.case, "v0": a.v0, "mu": a.mu, "final_state": r.states[-1].state, "stop_distance": r.stop_distance,
        "spec_ideal": spec, "ideal": ideal, "ratio": None if ideal is None or r.stop_distance is None else r.stop_distance / ideal,
        "peak_decel": r.peak_decel, "lateral_offset": r.lateral_offset, "collisions": col,
        "handover_ok": r.handover_ok, "duration": ep.duration, "final_y": float(ep.trace["y"][-1]),
    }))  # fmt: skip


if __name__ == "__main__":
    main()
