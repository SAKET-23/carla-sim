"""MPC benchmarks. Default: closed-loop solve time, prints p50/p90/p99/max and writes <run_dir>/metrics.json.
`--exp c1_02|c1_03|c1_04|c1_06` runs the control-1 experiments of the same name and writes `--out` (JSON);
unless `--quick`, every simulated run also gets a BEV video under `--video-dir` (untracked)."""

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def apply_timing_settings(path: str | None, threads: int | None = None) -> dict:
    """Sets thread env vars (and CPU affinity on Linux) from a timing-settings JSON and/or `threads`; returns the
    `timing_settings` record. Only effective for numpy/OSQP if called before they load (see the preparse below)."""
    cfg, src = {}, "mac_default"
    if path and Path(path).is_file():
        cfg, src = json.loads(Path(path).read_text()), path
    if threads is not None:
        cfg = {**cfg, "omp_num_threads": threads, "openblas_num_threads": threads}
    for var in _THREAD_VARS:
        if (v := cfg.get(var.lower())) is not None:
            os.environ[var] = str(v)
    if cfg.get("pin_cpus") and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cfg["pin_cpus"])
    return {"source": src, "decision": "none", **cfg}


def machine_info() -> dict:
    import numpy as np
    import osqp
    import scipy

    try:
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True, text=True
        ).stdout
    except OSError:
        cpu = ""
    try:  # cgroup v2 quota: "max 100000" or "<quota> <period>"
        q, per = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        quota = None if q == "max" else int(q) / int(per)
    except (OSError, ValueError):
        quota = None
    ver = {"python": platform.python_version(), "numpy": np.__version__, "osqp": osqp.__version__}
    ver["scipy"] = scipy.__version__
    try:
        import casadi

        ver["casadi"] = casadi.__version__
    except ImportError:
        pass
    thr = {v: os.environ.get(v) for v in _THREAD_VARS}
    return {
        "cpu": cpu.strip() or platform.processor() or platform.machine(), "cores": os.cpu_count(),
        "cpu_quota": quota, "versions": ver,
        "omp_num_threads": int(thr["OMP_NUM_THREADS"]) if thr["OMP_NUM_THREADS"] else None,
        "openblas_num_threads": int(thr["OPENBLAS_NUM_THREADS"]) if thr["OPENBLAS_NUM_THREADS"] else None,
    }  # fmt: skip


def _timing_args(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--timing-settings")
    return ap.parse_known_args(argv)[0]


if __name__ == "__main__":  # before numpy loads, so the thread variables take effect
    _a = _timing_args(sys.argv[1:])
    apply_timing_settings(_a.timing_settings, _a.threads)

import numpy as np

# deliberately reuses the test helpers (tests/mpc/helpers.py) for the benchmark scenarios
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # tests.mpc.helpers lives under the repo root
sys.path.insert(0, str(ROOT / "scripts"))  # make_video

import make_video

from hybrid_av.config import load_dataclass, make_run_dir
from hybrid_av.eval.runner import run_episode
from hybrid_av.features.extractor import BUMPER_EXTRA
from hybrid_av.geometry import obb_overlap
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ConstraintSpec, ObjectClass, ObjectState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import circle_reference, closed_loop, straight_reference
from tests.mpc.swerve_cases import CAR, closed_loop_obs, crossing_car, decel_reference, stopped_car

P, KMH = VehicleParams(), 1 / 3.6
SETTLE = 20  # ticks (1 s) at the end of a run that must be free of yield-row slack
VIDEO_DIR = ROOT / "runs/videos/x2_a9b"
CBF_VARIANTS = {"none": {}, "keep": {"cbf_gamma": 0.3}, "replace": {"cbf_gamma": 0.3, "cbf_mode": "replace"}}


def frenet_cfg(**kw) -> MPCConfig:
    return load_dataclass(MPCConfig, ROOT / "configs/mpc/frenet.yaml", kw)


def _video(name: str, trace: dict, metrics: dict | None, video_dir: Path | None) -> str | None:
    """trace.npz + metrics.json (for the outcome label) in <video_dir>/<name>/, video in <video_dir>/<name>.mp4."""
    if video_dir is None:
        return None
    d = video_dir / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "trace.npz", **trace)
    if metrics is not None:  # no metrics.json: the video shows no outcome label
        (d / "metrics.json").write_text(json.dumps(metrics))
    out = video_dir / f"{name}.mp4"
    make_video.main(["--litesim", str(d / "trace.npz"), "--out", str(out), "--last-png", str(d / "last.png")])
    return str(out)


def _plant_trace(out: dict, obs_fn, dt: float = 0.05) -> dict:
    """Trace for make_video from a closed_loop_obs run (unit plant: no route, no lanes)."""
    x, n = out["x"][:-1], len(out["results"])
    objs = [obs_fn(k * dt) for k in range(n)]
    na = max(1, max(len(o) for o in objs))
    xy, yaw, lw = np.full((n, na, 2), np.nan), np.full((n, na), np.nan), np.full((n, na, 2), np.nan)
    for k, o in enumerate(objs):
        for a, ob in enumerate(o):
            xy[k, a], yaw[k, a], lw[k, a] = (ob.x, ob.y), ob.yaw, (ob.length, ob.width)
    ax = np.array([r.control.ax for r in out["results"]])
    return {
        "t": np.arange(n) * dt, "x": x[:, 3], "y": x[:, 4], "psi": x[:, 5], "vx": x[:, 0],
        "steer": -out["u"][:, 0] / 0.7, "brake": np.clip(-ax / 4.5, 0, 1), "cross_track": x[:, 4],
        "infraction": np.zeros(n, np.int8), "actors_xy": xy, "actors_yaw": yaw, "actors_lw": lw,
    }  # fmt: skip


def _overlap(x, car: ObjectState) -> bool:
    return obb_overlap((x[3], x[4], x[5], P.length, P.width), (car.x, car.y, car.yaw, car.length, car.width))


def _plant_metrics(collided: bool) -> dict | None:
    """Unit plant: no route, so only a collision is an outcome worth labelling."""
    return {"infractions": {"collision_vehicle": 1}, "route_completion": 1.0} if collided else None


def _episode(cfg: MPCConfig, sc: Scenario):
    lm, sim = LongitudinalMap(), LiteSim(P, LongitudinalMap())
    stack = AutonomyStack(P, lm, cfg, ReferenceConfig())
    features = stack.features

    def oracle_mu(
        obs,
    ):  # the estimator needs lateral excitation: on a straight stop it stays at its prior of 1.0
        f = features(obs)
        f.mu_est = sc.base_mu
        return f

    stack.features = oracle_mu
    try:
        return run_episode(sim, sc, stack, ExpertPolicy())
    finally:
        sim.close()


def _episode_video(name, res, video_dir):
    m = {"infractions": res.infractions, "route_completion": res.route_completion, "deadlock": res.deadlock}
    return _video(name, res.trace, m, video_dir)


def _collisions(res) -> int:
    return sum(v for k, v in res.infractions.items() if k.startswith("collision"))


def _stopped(cfg, v_kmh, mu, seed, time_limit, name, video_dir) -> dict:
    sc = dataclasses.replace(stopped_car(v_kmh * KMH, mu, seed), time_limit=time_limit)
    res = _episode(cfg, sc)
    tr = res.trace
    gap = sc.actors[0].params["s"] - CAR[0] / 2 - (tr["x"][-1] + P.a + BUMPER_EXTRA)
    return {
        "v_kmh": v_kmh, "mu": mu, "seed": seed, "max_lateral": float(np.abs(tr["y"]).max()), "gap": float(gap),
        "collisions": _collisions(res), "peak_decel": float(-tr["ax"].min()), "slack_max": float(tr["slack_o"].max()),
        "yield_slack_after_settling": float(tr["slack_o"][-SETTLE:].max()),
        "video": _episode_video(name, res, video_dir),
    }  # fmt: skip


def _scripted_solve(mpc, specs_fn):
    solve = mpc.solve
    mpc.solve = lambda ego, ref, mu, obstacles=(): solve(
        ego, ref, mu, obstacles=obstacles, specs=specs_fn(ego)
    )


def _crossing(cfg, t_cross, x_path, y0, mu, scripted, name, video_dir) -> dict:
    obs_fn, mpc = crossing_car(t_cross, x_path), BicycleMPC(P, cfg)
    if scripted:  # CG limit = path - car half-width - margin - ego half-length; ref.s = x in decel_reference
        limit = x_path - 0.5 * CAR[1] - cfg.obstacle_margin - 0.5 * P.length
        _scripted_solve(mpc, lambda ego: [ConstraintSpec(1, 0, "yield", limit, 0.0, 1.0)])
    out = closed_loop_obs(mpc, decel_reference, obs_fn, np.array([6.0, 0, 0, -9.0, y0, 0]), 130, mu=mu)
    collided = any(_overlap(x, obs_fn(k * cfg.dt)[0]) for k, x in enumerate(out["x"]))
    so = np.array([r.slack_obstacle_max for r in out["results"]])
    return {
        "source": "scripted" if scripted else "from_reference", "mu": mu, "t_cross": t_cross, "x_path": x_path,
        "y0": y0, "max_lateral": float(np.abs(out["x"][:, 4] - y0).max()), "collision": bool(collided),
        "slack_max": float(so.max()), "yield_slack_after_settling": float(so[-SETTLE:].max()),
        "video": _video(name, _plant_trace(out, obs_fn), _plant_metrics(collided), video_dir),
    }  # fmt: skip


def c1_02(quick: bool, video_dir: Path | None) -> dict:
    cfg = frenet_cfg()
    grid = [(3.0, 0.05)] if quick else [(t, y) for t in (2.5, 3.0, 3.5) for y in (0.05, -0.05)]
    cases = [(s, mu) for s in (False, True) for mu in (1.0, 0.35)][: 1 if quick else 4]
    crossing = [
        _crossing(cfg, t, 4.0, y, mu, s, f"c1_02_plant_cross_{'scr' if s else 'ref'}_mu{mu}_t{t}_y{y}", video_dir)
        for s, mu in cases for t, y in grid
    ]  # fmt: skip
    runs = [(30, 1.0)] if quick else [(v, mu) for v in (30, 50, 70) for mu in (1.0, 0.35)]
    stopped = [
        _stopped(cfg, v, mu, 0, 15.0 if quick else 40.0, f"c1_02_stopped_{v}kmh_mu{mu}", video_dir)
        for v, mu in runs
    ]  # fmt: skip
    ok = lambda r: r["max_lateral"] < 0.2 and r["yield_slack_after_settling"] < 1e-3
    bars = {
        "crossing": "deviation < 0.2 m, no collision, no yield slack after settling, every run",
        "stopped": "deviation < 0.2 m, gap >= 3 m, no yield slack after settling, 6/6 runs",
    }
    summary = {
        "crossing_pass": all(ok(r) and not r["collision"] for r in crossing),
        "stopped_deviation_slack_pass": all(ok(r) and r["collisions"] == 0 for r in stopped),
        "stopped_gap_pass": all(r["gap"] >= 3.0 for r in stopped),
        "stopped_gap_min": min(r["gap"] for r in stopped), "stopped_gap_max": max(r["gap"] for r in stopped),
    }  # fmt: skip
    return {"experiment": "C1-02", "bars": bars, "crossing": crossing, "stopped": stopped, "summary": summary}


def _parked_ref_run(cfg, mu, name, video_dir) -> dict:
    """Controller-level: a reference that ignores a parked car 60 m ahead and keeps 70 km/h; only the rows can stop it."""
    car = ObjectState(1, ObjectClass.CAR, 60.0, 0.0, 0.0, 0.0, *CAR, 0.0, 0.0)
    ref_fn = lambda ego: straight_reference(ego, 70 * KMH)
    x0 = np.array([70 * KMH, 0, 0, 0, 0, 0])
    out = closed_loop_obs(BicycleMPC(P, cfg), ref_fn, lambda t: (car,), x0, 500, mu=mu)
    collided = any(_overlap(x, car) for x in out["x"])
    ax = np.array([r.control.ax for r in out["results"]])
    return {
        "terminal_stop": cfg.terminal_stop, "mu": mu,
        "gap": float(60.0 - CAR[0] / 2 - (out["x"][-1, 3] + P.a + BUMPER_EXTRA)), "collision": bool(collided),
        "peak_decel": float(-ax.min()), "final_speed": float(out["x"][-1, 0]),
        "video": _video(name, _plant_trace(out, lambda t: (car,)), _plant_metrics(collided), video_dir),
    }  # fmt: skip


def c1_03(quick: bool, video_dir: Path | None) -> dict:
    grid = [(1.0, 0)] if quick else [(mu, s) for mu in (1.0, 0.35) for s in range(3)]
    runs, sup = [], []
    for term in (False, True):
        cfg = frenet_cfg(terminal_stop=term)
        for mu, seed in grid:
            name = f"c1_03_term{int(term)}_mu{mu}_s{seed}"
            runs.append(
                {
                    "terminal_stop": term,
                    **_stopped(cfg, 70, mu, seed, 15.0 if quick else 40.0, name, video_dir),
                }
            )
        if not quick:
            sup += [
                _parked_ref_run(cfg, mu, f"c1_03_plant_ctl_term{int(term)}_mu{mu}", video_dir)
                for mu in (1.0, 0.35)
            ]

    def gap_ok(term):
        return all(
            r["gap"] >= 3.0 and r["collisions"] == 0
            for r in runs
            if r["terminal_stop"] == term and r["mu"] == 1.0
        )

    summary = {
        "with_bound_gap_pass": gap_ok(True), "without_bound_gap_pass": gap_ok(False),
        "gap_min_without": min(r["gap"] for r in runs if not r["terminal_stop"]),
        "gap_min_with": min(r["gap"] for r in runs if r["terminal_stop"]),
    }  # fmt: skip
    return {
        "experiment": "C1-03", "bars": "with the bound: gap >= 3 m at mu 1.0, 70 km/h; if without also passes, drop it",
        "runs": runs, "supplementary_reference_ignores_car": sup, "summary": summary,
    }  # fmt: skip


def _infeasible(cfg, name, video_dir) -> dict:
    """Ego 1 m/s; at tick 20 a yield row appears with the ego CG 0.5 m past it (clearance 1 m: the car is 0.5 m ahead)."""
    mpc, s_a = BicycleMPC(P, cfg), {}

    def specs(ego):
        if ego.t < 20 * cfg.dt - 1e-9:
            return ()
        s_a.setdefault("v", ego.x - 0.5)
        return [ConstraintSpec(1, 0, "yield", s_a["v"], 0.0, 1.0)]

    _scripted_solve(mpc, specs)
    out = closed_loop_obs(
        mpc, lambda e: straight_reference(e, 1.0), lambda t: (), np.array([1.0, 0, 0, 0, 0, 0]), 60
    )
    car = ObjectState(
        1,
        ObjectClass.CAR,
        s_a["v"] + 0.5 * P.length + cfg.obstacle_margin + 0.5 * CAR[0],
        0.0,
        0.0,
        0.0,
        *CAR,
        0.0,
        0.0,
    )
    u = np.array([[r.control.delta, r.control.ax] for r in out["results"]])
    collided = any(_overlap(x, car) for x in out["x"])
    obs_fn = lambda t: (car,) if t >= 20 * cfg.dt - 1e-9 else ()
    return {
        "variant": name, "first_step_delta": float(abs(u[20, 0] - u[19, 0])),
        "first_step_ax": float(abs(u[20, 1] - u[19, 1])), "collision": bool(collided),
        "min_gap": float(car.x - CAR[0] / 2 - (out["x"][:, 3].max() + P.length / 2)),
        "slack_max": float(max(r.slack_obstacle_max for r in out["results"])),
        "video": _video(f"c1_04_plant_infeasible_{name}", _plant_trace(out, obs_fn), _plant_metrics(collided), video_dir),
    }  # fmt: skip


def _cut_in(cfg, name, ttc, time_limit, video_dir) -> dict:
    """The ego-lane state right after a cut-in: a 4 m/s car `ttc` s of closing time ahead of the 10 m/s ego (LiteSim
    actors do not change lanes). first_step_* is the first command against the zero command before it."""
    v_e, v_l = 10.0, 4.0
    s0 = ttc * (v_e - v_l) + CAR[0] / 2 + P.a + BUMPER_EXTRA
    lead = ScriptedActor(1, ObjectClass.CAR, "lead", {"s0": s0, "v_cruise": v_l, "brake_t": -1.0})
    route = RouteBuilder.straight(300.0, v_e, 3.5)
    res = _episode(cfg, Scenario("cut_in", 0, route, None, (), 1.0, (lead,), (), (), time_limit, v_e, 0.0))
    tr = res.trace
    gap = tr["actors_xy"][:, 0, 0] - CAR[0] / 2 - (tr["x"] + P.a + BUMPER_EXTRA)
    return {
        "variant": name, "ttc": ttc, "collision": _collisions(res) > 0, "min_gap": float(np.nanmin(gap)),
        "first_step_delta": float(abs(tr["delta"][0])), "first_step_ax": float(abs(tr["ax"][0])),
        "peak_decel": float(-tr["ax"].min()), "mpc_fallbacks": res.mpc_fallbacks,
        "video": _episode_video(f"c1_04_cutin_{name}_ttc{ttc}", res, video_dir),
    }  # fmt: skip


def c1_04(quick: bool, video_dir: Path | None) -> dict:
    infeasible = [_infeasible(frenet_cfg(**kw), n, video_dir) for n, kw in CBF_VARIANTS.items()]
    cut = [
        _cut_in(frenet_cfg(**kw), n, ttc, 5.0 if quick else 12.0, video_dir)
        for ttc in ((1.5,) if quick else (1.5, 1.0))
        for n, kw in list(CBF_VARIANTS.items())[: 1 if quick else 3]
    ]
    return {
        "experiment": "C1-04",
        "bars": "CBF variant: no larger first-step jump than none, and no collision that none avoids",
        "infeasible_start": infeasible, "cut_in": cut,
    }  # fmt: skip


def c1_06(quick: bool, video_dir: Path | None) -> dict:
    steps = 60 if quick else 2000
    cfgs = {"legacy": MPCConfig()} | {
        f"J{J}_corridor{int(c)}": dataclasses.replace(frenet_cfg(), max_obstacles=J, use_corridor=c)
        for J in (4, 8) for c in (False, True)
    }  # fmt: skip
    p = {}
    for name, cfg in cfgs.items():
        out = closed_loop(
            BicycleMPC(P, cfg),
            lambda e: circle_reference(e, 40.0, 10.0),
            np.array([10.0, 0, 0, 0, 0, 0]),
            steps,
        )
        t = out["solve_time"][5:] * 1e3
        p[name] = (float(np.percentile(t, 50)), float(np.percentile(t, 99)))
    rows = [
        {"J": cfgs[n].max_obstacles, "corridor": cfgs[n].use_corridor, "p50_ms": v[0], "p99_ms": v[1],
         "p99_over_legacy": v[1] / p["legacy"][1]}
        for n, v in p.items() if n != "legacy"
    ]  # fmt: skip
    return {
        "experiment": "C1-06", "bars": "p99 < 2x legacy p99", "load_avg": list(os.getloadavg()),
        "legacy_p50_ms": p["legacy"][0], "legacy_p99_ms": p["legacy"][1], "steps": steps, "rows": rows,
    }  # fmt: skip


SOFT_S, HARD_S = 0.010, 0.040  # soft and hard solve deadlines (X6 Global Constraints)
HIST_EDGES_MS = [0, 1, 2, 5, 10, 20, 40, float("inf")]


def summarise(controller: str, total: np.ndarray, split: dict, discard: int = 50) -> dict:
    """Metrics schema shared by both controllers. `total` and the `split` arrays (assembly/update/solve) are
    per-tick seconds; the first `discard` ticks (warm-up) are left out of every statistic except n_ticks."""
    t = np.asarray(total)[discard:] * 1e3
    pct = {
        f"p{k}_ms": float(np.percentile(t, q)) for k, q in (("50", 50), ("90", 90), ("99", 99), ("999", 99.9))
    }
    return {
        "controller": controller, "n_ticks": len(total), "discard": discard, **pct, "max_ms": float(t.max()),
        "split": {f"{k}_ms": float(np.median(np.asarray(split[k])[discard:]) * 1e3) if k in split else 0.0
                  for k in ("assembly", "update", "solve")},
        "soft_misses": int((t > SOFT_S * 1e3).sum()), "hard_misses": int((t > HARD_S * 1e3).sum()),
        "histogram": {"edges_ms": HIST_EDGES_MS[:-1] + ["inf"], "counts": np.histogram(t, HIST_EDGES_MS)[0].tolist()},
    }  # fmt: skip


def run_closed_loop(mpc, scenario: str, steps: int, N: int = 20):
    """Circle or straight closed loop; returns total solve time and the assembly/update/solve split, per tick (s)."""
    if scenario == "straight":
        ref_fn = lambda e: straight_reference(e, 10.0, N)
    else:
        ref_fn = lambda e: circle_reference(e, 40.0, 10.0, N)
    osqp_t, solve = [], mpc.solve

    def timed(*a, **kw):
        res = solve(*a, **kw)
        osqp_t.append(
            getattr(mpc, "osqp_times", (0.0, res.solve_time))
        )  # not OSQP: all of it counts as solve
        return res

    mpc.solve = timed
    total = closed_loop(mpc, ref_fn, np.array([10.0, 0, 0, 0, 0, 0]), steps)["solve_time"]
    upd, sol = np.array(osqp_t).T
    return total, {"assembly": np.maximum(total - upd - sol, 0.0), "update": upd, "solve": sol}


def with_environment(m: dict, settings: dict, a) -> dict:
    """Adds machine, timing settings and the shared-machine record to a metrics dict."""
    return m | {
        "machine": machine_info(), "timing_settings": settings, "threads_flag": a.threads,
        "load_avg_start": list(os.getloadavg()), "note": a.note,
    }  # fmt: skip


def add_timing_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--threads", type=int, help="OMP/OpenBLAS thread count (recorded in the metrics)")
    ap.add_argument("--timing-settings", help="results/x0/mpc_timing.json; absent file = mac_default")
    ap.add_argument("--note", default="", help="free text, e.g. 'shared machine: other jobs running'")
    ap.add_argument("--metrics-out", type=Path, help="also write the metrics JSON here")


EXPERIMENTS = {"c1_02": c1_02, "c1_03": c1_03, "c1_04": c1_04, "c1_06": c1_06}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--scenario", choices=["straight", "circle"], default="circle")
    ap.add_argument("--exp", choices=sorted(EXPERIMENTS))
    ap.add_argument("--quick", action="store_true", help="--exp: one case per experiment, no videos")
    ap.add_argument("--out", type=Path, help="--exp: result JSON")
    ap.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    ap.add_argument(
        "--discard", type=int, default=5, help="warm-up ticks left out; 5 reproduces the old output"
    )
    add_timing_args(ap)
    a = ap.parse_args(argv)
    settings = apply_timing_settings(a.timing_settings, a.threads)
    if a.exp:
        res = EXPERIMENTS[a.exp](a.quick, None if a.quick else a.video_dir)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res.get("summary", {})))
        return
    params, cfg = VehicleParams(), MPCConfig()
    total, split = run_closed_loop(BicycleMPC(params, cfg), a.scenario, a.steps)
    m = {"scenario": a.scenario, "steps": a.steps} | summarise("ltv", total, split, a.discard)
    m["hz_at_p50"] = 1e3 / m["p50_ms"]
    m = with_environment(m, settings, a)
    d = make_run_dir("bench_mpc", {"params": params, "mpc": cfg})
    (d / "metrics.json").write_text(json.dumps(m, indent=2))
    if a.metrics_out:
        a.metrics_out.write_text(json.dumps(m, indent=2))
    print(
        f"{a.scenario}: p50 {m['p50_ms']:.2f} ms  p90 {m['p90_ms']:.2f} ms  p99 {m['p99_ms']:.2f} ms  "
        f"max {m['max_ms']:.2f} ms  ({m['hz_at_p50']:.0f} Hz at p50)  -> {d}/metrics.json"
    )


if __name__ == "__main__":
    main()
