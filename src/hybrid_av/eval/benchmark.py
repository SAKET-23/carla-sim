"""Methods x scenarios x seeds benchmark with percentile-bootstrap CIs (Plan/07-evaluation/metrics.md section 0)."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.config import load_dataclass
from hybrid_av.eval.metrics import ood_failed, saturation_fraction
from hybrid_av.eval.runner import run_episode
from hybrid_av.eval.seeds import guard_seeds
from hybrid_av.eval.stats import paired_bootstrap_ci
from hybrid_av.eval.stats import wilson_ci as wilson_interval
from hybrid_av.features.spec import FEATURE_NAMES
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy
from hybrid_av.policy.network import TorchPolicySource
from hybrid_av.rl.expert import ConstantAction, ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

_METRICS = {  # summary key -> row column
    "driving_score": "driving_score",
    "route_completion": "route_completion",
    "failure_rate": "failed",
    "complete_frac": "complete",
    "off_road": "off_road",
}


@dataclass
class BenchmarkReport:
    rows: list[dict]
    summary: dict


def _make_source(method: dict):
    kind = method["source"]
    if kind == "constant":
        return ConstantAction()
    if kind == "expert":
        return ExpertPolicy()
    if kind == "policy":
        if not Path(method["path"]).is_file():
            raise FileNotFoundError(f"policy checkpoint not found: {method['path']}")
        return TorchPolicySource(load_policy(Path(method["path"]))[0])
    raise ValueError(f"unknown source {kind!r}")


_ROOT = Path(__file__).resolve().parents[3]
_SAT_IDX = FEATURE_NAMES.index("target_curvature")
_NAN_ROW = dict.fromkeys(
    ("driving_score", "route_completion", "complete", "failed", "collisions", "max_lat_accel_ratio",
     "slack_friction_steps", "deadlock", "duration", "sat_target_curvature", "cross_track_rmse", "km",
     "off_road"),
    math.nan,
)  # fmt: skip


def _carla_setup():
    """Vehicle, longitudinal map, reference and tyre scale of the G2 final run (results/carla/README.md section 3.4)."""
    c = _ROOT / "configs"
    scale = yaml.safe_load((c / "scenarios/wet_curve.yaml").read_text())["carla_tire_friction_scale"]
    return (
        VehicleParams.from_yaml(c / "vehicle/carla_model3.yaml"),
        LongitudinalMap.from_yaml(c / "vehicle/carla_model3_longitudinal.yaml"),
        load_dataclass(ReferenceConfig, c / "reference/carla_reference.yaml"),
        scale,
    )


def _episode(source, family, seed, overrides, port):
    ref = ReferenceConfig()
    if port is None:
        params, lm = VehicleParams(), LongitudinalMap()
        sim, sc = LiteSim(params, lm), make_scenario(family, seed, overrides)
    else:
        from hybrid_av.sim.carla_backend.client import CarlaSimConfig
        from hybrid_av.sim.carla_backend.routes import carla_scenario
        from hybrid_av.sim.carla_backend.sim import CarlaSim

        params, lm, ref, scale = _carla_setup()
        ov = dict(overrides or {})
        route_set, route_index = ov.pop("route_set", None), ov.pop("route_index", None)
        sc = carla_scenario(
            make_scenario(family, seed, ov or None), family, seed, None,
            _ROOT / "configs/scenarios/carla_routes.yaml", True, route_set, route_index,
        )  # fmt: skip
        sim = CarlaSim(
            CarlaSimConfig(
                port=port, tm_port=port + 6000, town=sc.carla_route["town"], sensors=None,
                no_rendering=True, tire_friction_scale=scale, seed=seed,
            )
        )  # fmt: skip
    try:
        stack = AutonomyStack(params, lm, MPCConfig(), ref)
        stack.mpc.diagnostics = bool(
            os.environ.get("HYBRID_MPC_DIAG")
        )  # adds the mpc_act_* / mpc_iter trace columns
        res = run_episode(sim, sc, stack, source)
        return res, sim.route().length
    finally:
        sim.close()


def _run_one(task: tuple) -> dict:
    method, family, seed, overrides, port, trace_path = task
    base = {
        "method": method["name"],
        "family": family,
        "seed": seed,
        "route_set": (overrides or {}).get("route_set", ""),
    }
    source = _make_source(method)  # outside the retry: a bad source is a config error, not a CARLA crash
    for attempt in range(
        2 if port is not None else 1
    ):  # a CARLA server can fail an episode: one retry, fresh sim
        try:
            res, length = _episode(source, family, seed, overrides, port)
            break
        except Exception:
            if port is None:
                raise
    else:
        return {**base, **_NAN_ROW, "crashed": 1}
    if trace_path:
        np.savez(trace_path, **res.trace)
    return {
        **base,
        "driving_score": res.driving_score,
        "route_completion": res.route_completion,
        "complete": float(res.route_completion >= 1.0),
        "failed": float(ood_failed(res, family)),
        "collisions": sum(v for k, v in res.infractions.items() if k.startswith("collision_")),
        "max_lat_accel_ratio": res.max_lat_accel_ratio,
        "slack_friction_steps": res.slack_friction_steps,
        "deadlock": int(res.deadlock),
        "duration": res.duration,
        "crashed": 0,
        "sat_target_curvature": saturation_fraction(res.trace["z"], _SAT_IDX)
        if "z" in res.trace
        else math.nan,
        "cross_track_rmse": res.cross_track_rmse,
        "km": length / 1000.0,
        "off_road": float(res.infractions["off_road_m"] > 0),
    }


def _run_chunk(tasks: list[tuple]) -> list[dict]:
    return [_run_one(t) for t in tasks]


def _bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def _summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for method, family in dict.fromkeys((r["method"], r["family"]) for r in rows):
        cell_rows = [r for r in rows if r["method"] == method and r["family"] == family]
        sel = [r for r in cell_rows if not r["crashed"]]
        cell = {
            "n": len(sel),
            "crashed": len(cell_rows) - len(sel),
            "collisions_total": int(sum(r["collisions"] for r in sel)),
        }
        if not sel:  # every episode crashed: no statistics
            out.setdefault(method, {})[family] = cell
            continue
        for key, col in _METRICS.items():
            x = np.array([r[col] for r in sel], float)
            cell[key] = {"mean": float(x.mean()), "std": float(x.std()), "ci95": list(_bootstrap_ci(x))}
        out.setdefault(method, {})[family] = cell
    return out


def retention(rows: list[dict], edited: str = "edited_wet", base: str = "base_policy") -> dict:
    """Mean nominal driving score of `edited` over `base`, with a paired-bootstrap 95 % CI (by seed)."""

    def ds(method):
        return {
            r["seed"]: r["driving_score"]
            for r in rows
            if r["method"] == method and r["family"] == "nominal" and not r["crashed"]
        }

    e, b = ds(edited), ds(base)
    seeds = sorted(e.keys() & b.keys())
    ea, ba = np.array([e[k] for k in seeds]), np.array([b[k] for k in seeds])
    _, lo, hi = paired_bootstrap_ci(ea, ba, stat=np.mean)
    return {
        "edited": edited,
        "base": base,
        "n": len(seeds),
        "retention": float(ea.mean() / ba.mean()),
        "ci95": [1 + lo / float(ba.mean()), 1 + hi / float(ba.mean())],
    }


def _fmt(m: dict, nd: int) -> str:
    return f"{m['mean']:.{nd}f} [{m['ci95'][0]:.{nd}f}, {m['ci95'][1]:.{nd}f}]"


def _report_md(summary: dict) -> str:
    lines = [
        "| method | family | n | driving score | completion | failure rate | complete frac | off-road frac | collisions |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for method, fams in summary.items():
        for family, c in fams.items():
            lines.append(
                f"| {method} | {family} | {c['n']} | {_fmt(c['driving_score'], 1)} "
                f"| {_fmt(c['route_completion'], 3)} | {_fmt(c['failure_rate'], 3)} "
                f"| {_fmt(c['complete_frac'], 3)} | {_fmt(c['off_road'], 3)} | {c['collisions_total']} |"
            )
    return "\n".join(lines) + "\n"


def _tasks(
    methods: list[dict], scenarios: list[dict], servers: list[int], trace_dir: Path | None = None
) -> list[tuple]:
    """(method, family, seed, overrides, port, trace path); traces for the first 5 seeds of a cell (matrix section 4 step 2).

    Route-set cells (held-out town) write none: their file names would collide with the default route set's."""

    def trace_path(m, s, seed):
        keep = trace_dir and seed < s["seeds"][0] + 5 and not (s.get("overrides") or {}).get("route_set")
        return trace_dir / f"{m['name']}__{s['family']}__{seed}.npz" if keep else None

    pairs = [
        (m, s, seed)
        for m in methods
        for s in scenarios
        if m["name"] in s.get("methods", [m["name"]])  # optional per-scenario method filter
        for seed in range(s["seeds"][0], s["seeds"][0] + s["seeds"][1])
    ]
    return [
        (
            m,
            s["family"],
            seed,
            s.get("overrides"),
            servers[i % len(servers)] if servers else None,
            trace_path(m, s, seed),
        )
        for i, (m, s, seed) in enumerate(pairs)
    ]


def run_benchmark(
    cfg_path: str | Path,
    out_dir: str | Path,
    workers: int | None = None,
    policy_path: str | Path | None = None,
    servers: list[int] | None = None,
    heldout_ok: bool = False,
    purpose: str = "",
) -> BenchmarkReport:
    """Run every method on every scenario seed. Rows are sorted, so results do not depend on `workers`."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if cfg["backend"] not in ("litesim", "carla"):
        raise ValueError(f"unknown backend {cfg['backend']!r}")
    seeds = [s for sc in cfg["scenarios"] for s in range(sc["seeds"][0], sc["seeds"][0] + sc["seeds"][1])]
    guard_seeds(
        seeds,
        heldout_ok=heldout_ok,
        purpose=purpose,
        config_sha256=hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest(),
    )
    carla = cfg["backend"] == "carla"
    servers = servers or cfg.get("servers") or []
    if carla and not servers:
        raise ValueError("backend carla needs `servers: [ports]` (set it in the YAML or pass --servers)")
    methods = [
        {**m, "path": str(policy_path)} if policy_path and m["source"] == "policy" else m
        for m in cfg["methods"]
    ]
    for m in methods:  # fail fast on a missing checkpoint or unknown source, before any sim exists
        _make_source(m)
    out = Path(out_dir)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    (out / "policies").mkdir(exist_ok=True)
    for m in methods:
        if m["source"] == "policy":
            shutil.copyfile(m["path"], out / "policies" / f"{m['name']}.pt")
    tasks = _tasks(methods, cfg["scenarios"], servers if carla else [], out / "traces")
    workers = workers or os.cpu_count() or 1
    rows: list[dict] = []
    for mi, m in enumerate(methods):
        if mi and carla and cfg.get("restart_cmd"):  # benchmark-matrix.md section 4 step 3
            for port in servers:
                subprocess.run(cfg["restart_cmd"].format(port=port), shell=True, check=True)
        mt = [t for t in tasks if t[0] is m]
        if workers == 1:
            rows += _run_chunk(mt)
        elif carla:  # one process per server: two episodes never share a port at once
            chunks = [[t for t in mt if t[4] == p] for p in servers]
            with ProcessPoolExecutor(len(servers)) as ex:
                rows += [r for part in ex.map(_run_chunk, chunks) for r in part]
        else:
            with ProcessPoolExecutor(workers) as ex:
                rows += list(ex.map(_run_one, mt))
    order = {m["name"]: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (order[r["method"]], r["family"], r["seed"]))
    summary = _summarise(rows)
    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(_report_md(summary))
    if {"base_policy", "edited_wet"} <= set(order):
        (out / "retention.json").write_text(json.dumps(retention(rows), indent=2))
    return BenchmarkReport(rows, summary)


def _rate(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def _stat(vals: list[float], fmt: str = "{:.2f}") -> str:
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return fmt.format(float(np.mean(v))) if v else "-"


def family_table(rows: list[dict]) -> str:
    """Markdown KPI table per (family, mode) from X7 episode rows (scripts/run_x7_matrix.py)."""
    head = ("family", "mode", "n", "pass", "at-fault", "unavoidable", "min TTC", "peak decel", "peak jerk",
            "time in state", "detection p50/max", "MRM stop", "MRM lateral")  # fmt: skip
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for fam, mode in sorted({(r["family"], r["mode"]) for r in rows}):
        g = [r for r in rows if (r["family"], r["mode"]) == (fam, mode)]
        n, states, det = len(g), {}, []
        for r in g:
            for k, v in r["states"].items():
                states[k] = states.get(k, 0.0) + v / n
            det += [d for d in r["detection"].values() if math.isfinite(d)]
        det_s = f"{np.median(det):.1f}/{max(det):.1f}" if det else "-"
        cells = (
            fam, mode, str(n), _rate(sum(r["success"] for r in g), n), _rate(sum(r["at_fault"] > 0 for r in g), n),
            str(sum(r["unavoidable"] > 0 for r in g)), _stat([r["min_ttc"] for r in g]),
            _stat([r["peak_decel"] for r in g]), _stat([r["peak_jerk"] for r in g], "{:.1f}"),
            ", ".join(f"{k} {v:.1f}" for k, v in sorted(states.items())), det_s,
            _stat([r["mrm_stop"] for r in g], "{:.1f}"), _stat([r["mrm_lateral"] for r in g]),
        )  # fmt: skip
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
