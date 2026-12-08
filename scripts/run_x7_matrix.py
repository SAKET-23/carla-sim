"""X7 matrix runner: supervised episodes per family/mode/fault, rows to JSONL, KPI table (Plan X7 A11).

  uv run python scripts/run_x7_matrix.py --backend litesim --only lead_hard_brake --seeds 50000 5 --out /tmp/x7_smoke
--only accepts any scenario family (nominal too); --tables-only --in DIR rebuilds the table from DIR/rows.jsonl.
The carla backend runs on the pod (needs a running server); not exercised on the Mac.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.eval.benchmark import family_table
from hybrid_av.eval.collisions import at_fault
from hybrid_av.eval.final_bench import _COLLISIONS, _success
from hybrid_av.eval.supervised import run_supervised_episode
from hybrid_av.eval.supervisor import detection_delay
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy
from hybrid_av.policy.network import TorchPolicySource
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.safety.odd import OddMonitor
from hybrid_av.safety.supervisor import Supervisor
from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.pass_rules import peak_decel_jerk
from hybrid_av.sim.faults import FaultEvent
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from hybrid_av.viz.evidence.record import EvidenceRecorder, file_hashes

ROOT = Path(__file__).resolve().parents[1]
DEV = range(50000, 50050)
FAULTS = {
    "camera_blind": ("camera", "blind"),
    "camera_dropout": ("camera", "dropout"),
    "lidar_dropout": ("lidar", "dropout"),
    "controller_kill": ("node:mpc_node", "kill"),
}


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _guard(seeds) -> None:
    bad = [s for s in seeds if s not in DEV]
    if bad:
        raise SystemExit(
            f"seed {bad[0]} outside the development range 50000-50049 (held-out seeds start at 100000)"
        )


def expand(cfg: dict) -> list[dict]:
    """One job per episode: family rows (config modes, plus l3 for l3_families) and the fault matrix on nominal."""
    jobs = []
    for f in cfg["families"]:
        modes = [*f["modes"], *(["l3"] if f["family"] in cfg["l3_families"] else [])]
        lo, n = f["seeds"]
        jobs += [
            {"family": f["family"], "mode": m, "seed": s, "fault": None}
            for m in modes
            for s in range(lo, lo + n)
        ]
    fm = cfg["fault_matrix"]
    lo, n = fm["seeds"]
    jobs += [
        {"family": "nominal", "mode": m, "seed": s, "fault": (tgt, t)}
        for tgt in fm["targets"] for t in fm["times"] for m in fm["modes"] for s in range(lo, lo + n)
    ]  # fmt: skip
    _guard(j["seed"] for j in jobs)
    return jobs


def litesim_episode(
    job: dict,
    cfg: dict,
    log_path: Path | None = None,
    trace_path: Path | None = None,
    policy: Path | None = None,
    evidence: Path | None = None,
) -> dict:
    """One supervised LiteSim episode as a table row. Route planner; `policy` a checkpoint (the shipped base policy),
    None the neutral ConstantAction (mpc_only)."""
    params, lm = VehicleParams(), LongitudinalMap()
    scn = make_scenario(job["family"], job["seed"])
    faults = ()
    if job["fault"]:
        tgt, t = FAULTS[job["fault"][0]][0], job["fault"][1]
        faults = (FaultEvent(tgt, FAULTS[job["fault"][0]][1], t, None),)
    sup_cfg = yaml.safe_load((ROOT / "configs/safety/supervisor.yaml").read_text())
    sup = Supervisor(job["mode"], {**sup_cfg, "planner": cfg["planner"]}, sup_cfg["tor_s"])
    odd = OddMonitor(yaml.safe_load((ROOT / "configs/safety/odd.yaml").read_text()))
    driver = ScriptedDriver(cfg["l3_reaction_s"] if job["mode"] == "l3" else None)
    stack = AutonomyStack(
        params,
        lm,
        MPCConfig(creep_linearize=cfg.get("occlusion_cap", True)),
        ReferenceConfig(),
        planner=cfg["planner"],
        junction_yield=True,
        occlusion_cap=cfg.get("occlusion_cap", True),
        friction_cap_mu=cfg.get("friction_cap_mu"),
        gap_accept_a=cfg.get("gap_accept_a"),
    )
    source = TorchPolicySource(load_policy(policy)[0]) if policy else ConstantAction()
    sim = LiteSim(params, lm)
    rec = EvidenceRecorder(evidence, sim, sim.dt, 2, (), safety=True) if evidence else None
    r = run_supervised_episode(sim, scn, stack, source, sup, driver, odd, faults=faults, log_path=log_path, on_tick=rec.on_tick if rec else None)  # fmt: skip
    if rec:  # level = supervisor state (NOMINAL, DEGRADED, TOR/MANUAL, MRM/STOPPED), aeb = AEB engaged
        rec.finish(
            r.episode, sim.route(),
            {"scenario": job["family"], "seed": job["seed"], "backend": "litesim", "source": "x7 supervised, " + (f"policy {policy.name}" if policy else "neutral"),
             "planner": cfg["planner"], "mode": job["mode"], "occlusion_cap": cfg.get("occlusion_cap", True),
             "config_hashes": file_hashes({"policy": policy, "supervisor": ROOT / "configs/safety/supervisor.yaml", "odd": ROOT / "configs/safety/odd.yaml"}),
             "host": platform.node()},
        )  # fmt: skip
    ep, tr = r.episode, r.episode.trace
    if trace_path:
        np.savez(trace_path, **tr)
    collided = bool(np.isin(tr["infraction"], _COLLISIONS).any())
    ids = sorted(int(k[3:-2]) for k in tr if k.startswith("act") and k.endswith("_x"))
    af = sum(at_fault(tr, i) for i in ids) if collided else 0
    states = {}
    for o in r.states:
        states[o.state] = states.get(o.state, 0.0) + 0.1
    jerk = peak_decel_jerk(tr)[1]
    det = detection_delay(r.states, (*scn.faults, *faults))
    return dict(
        job, policy=policy.stem if policy else "neutral", success=_success(job["family"], scn, ep), at_fault=int(af), unavoidable=int(collided and af == 0),
        min_ttc=float(ep.min_ttc), peak_decel=float(peak_decel_jerk(tr)[0]), peak_jerk=jerk, states=states,
        detection={k: (v if np.isfinite(v) else None) for k, v in det.items()}, mrm_stop=r.stop_distance,
        mrm_lateral=r.lateral_offset,
    )  # fmt: skip


def _rows_for_table(rows: list[dict]) -> list[dict]:
    return [
        r | {"detection": {k: (np.inf if v is None else v) for k, v in r["detection"].items()}} for r in rows
    ]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--backend", choices=("litesim", "carla"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lanes", type=int, default=1, help="carla: parallel servers (pod only)")
    ap.add_argument("--only", help="comma-separated families")
    ap.add_argument("--seeds", nargs=2, type=int, metavar=("LO", "N"))
    ap.add_argument(
        "--trace-seeds",
        type=int,
        nargs="*",
        default=[],
        help="save trace.npz + sup.jsonl of these seeds (for videos)",
    )
    ap.add_argument(
        "--evidence-seeds",
        type=int,
        nargs="*",
        default=[],
        help="write an evidence pack of these seeds to OUT/evidence/<job>",
    )
    ap.add_argument("--policy", type=Path, help="base-policy checkpoint (default: neutral ConstantAction)")
    ap.add_argument("--no-occlusion-cap", action="store_true", help="baseline: stack flag off")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--in", dest="inp", type=Path)
    a = ap.parse_args(argv)
    cfg = load_config(a.config) | (
        {"occlusion_cap": False, "gap_accept_a": None} if a.no_occlusion_cap else {}
    )
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        rows = [json.loads(line) for line in (a.inp / "rows.jsonl").read_text().splitlines()]
    else:
        if a.backend == "carla":
            raise SystemExit(
                "carla backend runs on the pod (infra/runpod/x7/run_matrix.sh); not available here"
            )
        jobs = expand(cfg)
        if a.only or a.seeds:  # a subset: no fault matrix; unknown families (nominal) run in L4
            known = {f["family"]: f for f in cfg["families"]}
            lo, n = a.seeds or (50000, 50)
            jobs = []
            for fam in a.only.split(",") if a.only else known:
                modes = known[fam]["modes"] if fam in known else ["l4"]
                jobs += [
                    {"family": fam, "mode": m, "seed": s, "fault": None}
                    for m in modes
                    for s in range(lo, lo + n)
                ]
            _guard(j["seed"] for j in jobs)
        rows = []
        with (a.out / "rows.jsonl").open("w") as f:
            for j in jobs:
                d = a.out / "media" / f"{j['family']}_{j['mode']}_{j['seed']}"
                keep = j["seed"] in a.trace_seeds
                if keep:
                    d.mkdir(parents=True, exist_ok=True)
                ev = a.out / "evidence" / d.name if j["seed"] in a.evidence_seeds else None
                rows.append(
                    litesim_episode(
                        j,
                        cfg,
                        d / "sup.jsonl" if keep else None,
                        d / "trace.npz" if keep else None,
                        a.policy,
                        ev,
                    )
                )
                f.write(json.dumps(rows[-1]) + "\n")
                f.flush()
    table = family_table(_rows_for_table(rows))
    (a.out / "table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
