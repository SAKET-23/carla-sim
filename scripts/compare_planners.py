"""NB-5: Frenet lattice vs Hybrid A* vs RRT* / informed RRT* vs potential field on four fixed 2D scenes.

Writes results/planning/baselines/{table.md,results.json}; with --video also the comparison videos under
runs/evidence/nb_planning/ (untracked). Trial 0 is the nominal start, trials 1..N-1 jitter the start pose (seeded).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lattice_scene import lattice_plan

from hybrid_av.planning.baselines.hybrid_astar import hybrid_astar
from hybrid_av.planning.baselines.potential_field import potential_field
from hybrid_av.planning.baselines.rrt_star import rrt_star
from hybrid_av.planning.baselines.scene import metrics, scenes

ITERS = 2000
PLANNERS = {  # name -> (fn(scene, start, seed), lane scenes only)
    "frenet_lattice": (lambda s, q, i: lattice_plan(s, q), True),
    "hybrid_astar": (lambda s, q, i: hybrid_astar(s, q), False),
    "rrt_star": (lambda s, q, i: rrt_star(s, ITERS, i, False, start=q), False),
    "informed_rrt_star": (lambda s, q, i: rrt_star(s, ITERS, i, True, start=q), False),
    "apf_classic": (lambda s, q, i: potential_field(s, False, start=q), False),
    "apf_improved": (lambda s, q, i: potential_field(s, True, start=q, seed=i, escapes=12), False),
}


def start_for(scene, trial):
    if trial == 0:
        return scene.start
    r = np.random.default_rng(1000 + trial)
    j = r.uniform(-1, 1, 3) * (0.0, 0.1, 0.03)
    q = (scene.start[0], scene.start[1] + j[1], scene.start[2] + j[2])
    return q if scene.free(np.array([q]), 0.35) else scene.start


def failure(plan, m):
    if m["success"]:
        return ""
    if plan.stuck:
        return "stuck"
    return "no path" if plan.path is None else ("collision" if m["clearance"] <= 0 else "off goal")


def run_all(trials):
    out, first = {}, {}
    for sn, sc in scenes().items():
        for pn, (fn, lane_only) in PLANNERS.items():
            if lane_only and sc.route_y is None:
                continue
            rows = []
            for i in range(trials):
                plan = fn(sc, start_for(sc, i), i)
                m = metrics(sc, plan)
                rows.append(
                    dict(
                        **m,
                        time=plan.time,
                        nodes=plan.nodes,
                        fail=failure(plan, m),
                        first=plan.info.get("t_first"),
                    )
                )
                if i == 0:
                    first[(sn, pn)] = (plan, m)
            out[f"{sn}/{pn}"] = rows
            print(sn, pn, sum(r["success"] for r in rows), "/", trials, flush=True)
    return out, first


def table(res, trials):
    L = [
        f"# Planning baselines: {trials} seeded trials per scene (start pose jittered, trial 0 nominal)",
        "",
        "Success = path ends within 1 m of the goal and the footprint (4.7 x 1.9 m) never touches an obstacle.",
        "Length, clearance, kappa: median over successful trials. kappa = max curvature, feasible if <= 1.15 x tan(0.7)/2.8",
        "(bicycle limit 0.30 1/m). Time: p50 / p99 over all trials; the lattice time is the sum of its 1 Hz re-plans.",
        "",
    ]
    for sn in scenes():
        L += [
            f"## {sn}",
            "",
            "| planner | success | length m | min clearance m | max kappa 1/m | feasible | time p50 / p99 ms | failures |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for key, rows in res.items():
            if not key.startswith(sn + "/"):
                continue
            ok = [r for r in rows if r["success"]]
            med = lambda k, ok=ok: f"{np.median([r[k] for r in ok]):.2f}" if ok else "-"
            t = [r["time"] * 1e3 for r in rows]
            fails = {f: sum(r["fail"] == f for r in rows) for f in {r["fail"] for r in rows} - {""}}
            note = ", ".join(f"{f} x{n}" for f, n in fails.items())
            firsts = [r["first"] * 1e3 for r in rows if r["first"]]
            if firsts:
                note += f"{', ' if note else ''}first solution p50 {np.median(firsts):.0f} ms ({len(firsts)}/{len(rows)})"
            if key.endswith("apf_classic") and sn == "u_trap" and not ok:
                note += " THEORETICAL FAILURE (local minimum in the U)"
            fe = f"{sum(r['feasible'] for r in ok)}/{len(ok)}" if ok else "-"
            L.append(
                f"| {key.split('/')[1]} | {len(ok)}/{len(rows)} | {med('length')} | {med('clearance')} | {med('kappa')} | {fe} "
                f"| {np.percentile(t, 50):.0f} / {np.percentile(t, 99):.0f} | {note or '-'} |"
            )
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--out", default="results/planning/baselines")
    ap.add_argument("--video", default=None, help="evidence directory, e.g. runs/evidence/nb_planning")
    a = ap.parse_args()
    res, first = run_all(a.trials)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "table.md").write_text(table(res, a.trials) + "\n")
    print((out / "table.md").read_text())
    if a.video:
        from planner_video import render_all

        render_all(first, Path(a.video))
