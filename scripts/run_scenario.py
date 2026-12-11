"""Run one scenario episode in LiteSim or CARLA; writes trace.npz, metrics.json and episode.png to a run directory."""

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import get_args, get_type_hints

import numpy as np

from hybrid_av.config import load_dataclass, make_run_dir
from hybrid_av.eval.criticality import min_time_headway
from hybrid_av.eval.metrics import steady_state_metrics
from hybrid_av.eval.plots import plot_episode
from hybrid_av.eval.recorder import Recorder, write_rig
from hybrid_av.eval.runner import run_episode
from hybrid_av.eval.seeds import LEDGER, HeldoutSeedError, guard_seeds
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.mpc.nmpc import NMPCConfig
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy, policy_hash
from hybrid_av.policy.network import TorchPolicySource
from hybrid_av.rl.expert import ConstantAction, ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.carla_backend.client import CarlaSimConfig
from hybrid_av.sim.carla_backend.evidence import estimate_bytes_per_tick, write_evidence_rig
from hybrid_av.sim.carla_backend.routes import carla_scenario as _carla_scenario
from hybrid_av.sim.carla_backend.sensors import load_rig
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from hybrid_av.viz.evidence.record import EvidenceRecorder, check_disk, file_hashes

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # render_evidence, make_video
ROUTES = _ROOT / "configs/scenarios/carla_routes.yaml"
RIG = _ROOT / "configs/sensors/carla_rig.yaml"


def carla_scenario(sc, family, seed, town, route_set=None, route_index=None):
    try:
        return _carla_scenario(sc, family, seed, town, ROUTES, True, route_set, route_index)
    except LookupError as e:
        raise SystemExit(str(e)) from None


def _gpu_mib() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        return max(float(v) for v in out.split())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return float("nan")


class Measured:
    """Wraps a Sim: ends the episode after `ticks` steps and records the wall-clock tick rate and peak GPU memory."""

    def __init__(self, sim, ticks: int | None):
        self._sim, self._ticks = sim, ticks

    def __getattr__(self, name):  # dt, route, close, ...
        return getattr(self._sim, name)

    def reset(self, scenario):
        self.k, self.mem, self.t0, self.t1 = 0, [], None, None
        return self._sim.reset(scenario)

    def step(self, cmd):
        self.t0 = self.t0 or time.perf_counter()
        obs, info = self._sim.step(cmd)
        self.t1, self.k = time.perf_counter(), self.k + 1
        if self.k % 10 == 1:
            self.mem.append(_gpu_mib())
        if self._ticks and self.k >= self._ticks:
            info = dataclasses.replace(info, timeout=True)
        return obs, info

    @property
    def peak(self) -> float:
        return max((m for m in self.mem if not math.isnan(m)), default=float("nan"))

    def rate(self) -> float:
        return self.k / (self.t1 - self.t0) if self.k else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="nominal", choices=get_args(get_type_hints(make_scenario)["family"]))
    ap.add_argument("--seed", type=int, default=50000)  # a dev seed: the old default 100000 is held out
    ap.add_argument(
        "--source",
        default="constant",
        help="constant | expert | policy:<path>, e.g. policy:results/litesim/heldout/policies/base_policy.pt (the X1 A7 base policy)",
    )
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--backend", choices=["litesim", "carla"], default="litesim")
    ap.add_argument("--vehicle", type=Path, help="VehicleParams YAML (default: the built-in defaults)")
    ap.add_argument("--longitudinal-map", type=Path, help="LongitudinalMap YAML (default: the built-in map)")
    ap.add_argument(
        "--reference-config", type=Path, help="ReferenceConfig YAML (default: the built-in defaults)"
    )
    ap.add_argument("--mpc-config", type=Path, help="MPCConfig YAML (default: the built-in defaults)")
    ap.add_argument(
        "--nmpc-config",
        type=Path,
        help="NMPCConfig YAML for --controller nmpc (default: configs/mpc/nmpc.yaml)",
    )
    ap.add_argument(
        "--controller",
        choices=["ltv", "nmpc"],
        default="ltv",
        help="ltv: OSQP LTV-MPC; nmpc: acados SQP-RTI NMPC (configs/mpc/nmpc.yaml; needs acados, infra/runpod/install_acados.sh)",
    )
    ap.add_argument(
        "--planner",
        choices=["route", "frenet"],
        default="route",
        help="route: reference from the route; frenet: lattice",
    )
    ap.add_argument(
        "--lattice-config",
        type=Path,
        help="LatticeConfig YAML for --planner frenet (default: configs/planning/frenet.yaml)",
    )
    ap.add_argument("--town", help="CARLA town (overrides the scenario's)")
    ap.add_argument("--route-set", help="carla_routes.yaml set, e.g. town10hd (key <family>_<set>)")
    ap.add_argument("--route-index", type=int, help="route in the set (default: seed %% set size)")
    ap.add_argument(
        "--quality", choices=["Low", "Epic"], default="Low", help="recorded only; set at server launch"
    )
    ap.add_argument("--ticks", type=int, help="stop after this many steps")
    ap.add_argument(
        "--measure", action="store_true", help="append tick rate and peak GPU memory to <out>/vram.csv"
    )
    ap.add_argument(
        "--mode", choices=["A", "C"], default="C", help="A: no rendering, no sensors; C: full sensor rig"
    )
    ap.add_argument(
        "--record", type=Path, metavar="DIR",
        help="CARLA only: save rendered camera frames + frames.csv + trace/metrics to DIR "
        "(turns rendering on and replaces the sensor rig with the recording cameras; slower, see make_video.py)",
    )  # fmt: skip
    ap.add_argument("--sensors", type=Path, help="CARLA --mode C: sensor rig YAML instead of configs/sensors/carla_rig.yaml")
    ap.add_argument("--record-views", default="chase", help="comma list from: chase, bev")
    ap.add_argument(
        "--record-every", type=int, default=2, help="save every k-th tick (2 = 10 fps at dt 0.05)"
    )
    ap.add_argument(
        "--evidence", type=Path, metavar="DIR",
        help="record an evidence pack to DIR (Plan/10-extension-l3l4/evidence-recording.md); CARLA: rig groups + GT actors "
        "+ stack outputs, LiteSim: ego, actors, route, MPC plan, supervisor. Refuses if < 20 GB would stay free",
    )  # fmt: skip
    ap.add_argument(
        "--rig", type=Path, default=_ROOT / "configs/sensors/carla_rig_v2.yaml", help="--evidence, CARLA"
    )
    ap.add_argument(
        "--rig-groups", default="base,nav", help="--evidence, CARLA: rig groups, e.g. base,nav,surround"
    )
    ap.add_argument(
        "--safety", action="store_true", help="stack with the fallback chain and AEB (records the supervisor)"
    )
    ap.add_argument(
        "--junction-gap",
        action="store_true",
        help="junction go/no-go as in run_x7_matrix.py: junction_yield, occlusion_cap, gap_accept_a 1.45, creep_linearize",
    )
    ap.add_argument(
        "--layouts", default="", help="--evidence: render these layouts after the run, e.g. L1,L5,L6"
    )
    ap.add_argument(
        "--heldout-purpose", help="required for seeds >= 100000 (held out); appends a ledger line"
    )
    ap.add_argument("--heldout-ledger", type=Path, default=LEDGER, help="held-out use ledger (JSON lines)")
    a = ap.parse_args()
    try:
        guard_seeds(
            [a.seed],
            heldout_ok=a.heldout_purpose is not None,
            purpose=a.heldout_purpose or "",
            ledger_path=a.heldout_ledger,
        )
    except HeldoutSeedError as e:
        ap.error(f"{e} (held out: pass --heldout-purpose)")
    views = a.record_views.split(",")
    if a.record and a.backend != "carla":
        ap.error("--record needs --backend carla")
    if a.record and a.evidence:
        ap.error("--record and --evidence are exclusive")
    if a.record and not set(views) <= {"chase", "bev"}:
        ap.error("--record-views: chase and/or bev")
    phash = None
    if a.source == "constant":
        source = ConstantAction()
    elif a.source == "expert":
        source = ExpertPolicy()
    elif a.source.startswith("policy:"):
        path = Path(a.source[7:])
        if not path.is_file():
            raise SystemExit(f"policy checkpoint not found: {path}")
        policy = load_policy(path)[0]
        source, phash = TorchPolicySource(policy), policy_hash(policy)
    else:
        ap.error(f"unknown source {a.source!r}")
    params = VehicleParams.from_yaml(a.vehicle) if a.vehicle else VehicleParams()
    lm = LongitudinalMap.from_yaml(a.longitudinal_map) if a.longitudinal_map else LongitudinalMap()
    mpc = load_dataclass(MPCConfig, a.mpc_config) if a.mpc_config else MPCConfig()
    ref = load_dataclass(ReferenceConfig, a.reference_config) if a.reference_config else ReferenceConfig()
    lattice = load_dataclass(LatticeConfig, a.lattice_config or _ROOT / "configs/planning/frenet.yaml")
    sc = make_scenario(a.family, a.seed)
    specs = []
    if a.backend == "carla":
        sc = carla_scenario(sc, a.family, a.seed, a.town, a.route_set, a.route_index)
        if a.evidence:  # chase view + the rig groups; rendering on
            a.evidence.mkdir(parents=True, exist_ok=True)
            sensors = write_evidence_rig(
                a.rig, set(a.rig_groups.split(",")), ["chase"], a.evidence / "rig.yaml"
            )
            specs, no_rendering = load_rig(sensors), False
        elif a.record:  # --record overrides --mode: cameras need rendering
            a.record.mkdir(parents=True, exist_ok=True)
            sensors, no_rendering = write_rig(a.record / "rig.yaml", views), False
        else:
            sensors, no_rendering = (None if a.mode == "A" else a.sensors or RIG), a.mode == "A"
        sim = CarlaSim(
            CarlaSimConfig(
                town=sc.carla_route["town"], quality=a.quality, sensors=sensors, no_rendering=no_rendering
            )
        )
        if a.record:
            sim = Recorder(sim, a.record, views, a.record_every)
    else:
        sim = LiteSim(params, lm)
    sim = Measured(sim, a.ticks)
    rec = None
    if a.evidence:
        ticks = a.ticks or int(sc.time_limit / sim.dt)
        check_disk(a.evidence, ticks * estimate_bytes_per_tick(specs, a.record_every, sim.dt))
        rec = EvidenceRecorder(a.evidence, sim, sim.dt, a.record_every, specs, a.safety)
    try:
        nmpc = (
            load_dataclass(NMPCConfig, a.nmpc_config or _ROOT / "configs/mpc/nmpc.yaml")
            if a.controller == "nmpc"
            else None
        )
        gap = (
            {"junction_yield": True, "occlusion_cap": True, "gap_accept_a": 1.45} if a.junction_gap else {}
        )  # as run_x7_matrix.py
        if a.junction_gap:
            mpc = dataclasses.replace(mpc, creep_linearize=True)
        stack = AutonomyStack(
            params,
            lm,
            mpc,
            ref,
            a.planner,
            lattice,
            controller=a.controller,
            safety=a.safety,
            nmpc_cfg=nmpc,
            **gap,
        )
        stack.mpc.diagnostics = bool(os.environ.get("HYBRID_MPC_DIAG"))  # mpc_act_* / mpc_iter trace columns, as benchmark._episode
        res = run_episode(sim, sc, stack, source, on_tick=rec.on_tick if rec else None)
        route = sim.route()
    finally:
        sim.close()
    if a.measure:
        a.out.mkdir(parents=True, exist_ok=True)
        vram = a.out / "vram.csv"
        if not vram.exists():
            vram.write_text("backend,town,quality,mode,ticks,ticks_per_s,peak_vram_mib\n")
        town = sc.carla_route["town"] if sc.carla_route else ""
        with vram.open("a") as f:
            f.write(f"{a.backend},{town},{a.quality},{a.mode},{sim.k},{sim.rate():.2f},{sim.peak:.0f}\n")
    d = make_run_dir(
        f"{a.family}_{a.seed}",
        {
            "params": params,
            "mpc": mpc,
            "ref": ref,
            "args": {
                "family": a.family,
                "seed": a.seed,
                "source": a.source,
                "backend": a.backend,
                "policy_hash": phash,
                "planner": a.planner,
                "controller": a.controller,
                "safety": a.safety,
                "junction_gap": a.junction_gap,
            },
        },
        root=a.out,
    )
    np.savez(d / "trace.npz", **res.trace)
    meta = {k: v for k, v in dataclasses.asdict(res).items() if k != "trace"}
    if a.backend == "carla":  # sc.junction_s describes the LiteSim route, not the CARLA one driven
        sc = dataclasses.replace(sc, junction_s=tuple(sim.junction_intervals()))
    meta.update(steady_state_metrics(res.trace, sc, sim.dt))
    meta["min_headway"] = min_time_headway(res.trace)  # s to the car ahead in the own lane; min_ttc is already in meta
    if phash:
        meta["policy_hash"] = phash
    (d / "metrics.json").write_text(json.dumps(meta, indent=2))
    plot_episode(res, route, d / "episode.png")
    if rec:
        rec.finish(
            res, route,
            {
                "scenario": a.family, "seed": a.seed, "backend": a.backend, "source": a.source, "planner": a.planner,
                "town": sc.carla_route["town"] if sc.carla_route else None, "weather": sc.weather,
                "carla_version": "0.9.16" if a.backend == "carla" else None, "gpu_mib_peak": sim.peak,
                "rig": str(a.rig) if specs else None, "rig_groups": a.rig_groups.split(",") if specs else [],
                "config_hashes": file_hashes({"rig": a.rig if specs else None, "mpc": a.mpc_config, "reference": a.reference_config, "vehicle": a.vehicle}),
            },
            extra={"episode": meta},
        )  # fmt: skip
        print(f"evidence pack -> {a.evidence}")
        for layout in filter(None, a.layouts.split(",")):
            from render_evidence import render  # scripts/ is on sys.path when run as a script

            render(a.evidence, layout, a.evidence / "video" / f"{layout}.mp4")
    if a.record:  # make the record dir self-contained for make_video.py
        for name in ("trace.npz", "metrics.json"):
            shutil.copy(d / name, a.record / name)
    print(
        f"{a.family} seed {a.seed} {a.source} {a.controller}: completion {res.route_completion:.3f} "
        f"infractions { {k: v for k, v in res.infractions.items() if v} } "
        f"duration {res.duration:.1f}s DS {res.driving_score:.1f} -> {d}"
    )


if __name__ == "__main__":
    main()
