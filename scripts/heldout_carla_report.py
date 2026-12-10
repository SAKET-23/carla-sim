"""SR-1 held-out CARLA matrix report: python scripts/heldout_carla_report.py RUNS_DIR [--out results/carla/heldout].

RUNS_DIR holds <route>_<source>_<seed>/ folders (route town01|town10hd|highway|wet|merge, source policy|expert|constant),
each with try1/, try2/ ... and a video.mp4. The last try with a metrics.json counts (earlier tries are server crashes).
PASSED = route complete, driving score 100, no infraction (same rule as scripts/summarize_carla_runs.py).
Writes README.md (pass rates with Wilson 95 % CIs, paired McNemar tests with Holm correction, failed runs) and runs.csv.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hybrid_av.eval.stats import holm, mcnemar_exact, wilson_ci

ROUTES = ["town01", "town10hd", "highway", "wet", "merge"]
SOURCES = ["policy", "expert", "constant"]
PAIRS = [("policy", "expert"), ("policy", "constant"), ("expert", "constant")]


def is_pass(m: dict) -> bool:
    return (
        m["route_completion"] >= 0.999 and m["driving_score"] >= 99.95 and not any(m["infractions"].values())
    )


def load(root: Path) -> list[dict]:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        route, source, seed = d.name.rsplit("_", 2)
        tries = sorted(d.glob("try*"), key=lambda t: int(t.name[3:]))
        ms = [m for t in tries for m in sorted(t.rglob("metrics.json"))[-1:]]
        r = {
            "route": route,
            "source": source,
            "seed": int(seed),
            "tries": len(tries),
            "video": (d / "video.mp4").exists(),
        }
        if not ms:
            rows.append(
                r | {"status": "NO RESULT", "completion": None, "driving_score": None, "infractions": ""}
            )
            continue
        m = json.loads(ms[-1].read_text())
        inf = ";".join(f"{k}={v}" for k, v in m["infractions"].items() if v)
        rows.append(r | {"status": "PASSED" if is_pass(m) else "FAILED", "completion": round(m["route_completion"], 3),
                         "driving_score": round(m["driving_score"], 1), "infractions": inf or "none"})  # fmt: skip
    return rows


def pass_table(rows: list[dict]) -> list[str]:
    md = ["| route | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for route in ROUTES + ["all"]:
        cells = []
        for s in SOURCES:
            rr = [
                r
                for r in rows
                if r["source"] == s
                and (route == "all" or r["route"] == route)
                and r["completion"] is not None
            ]
            k, n = sum(r["status"] == "PASSED" for r in rr), len(rr)
            lo, hi = wilson_ci(k, n)
            ds = np.mean([r["driving_score"] for r in rr]) if rr else float("nan")
            cells.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}] DS {ds:.1f}" if n else "no runs")
        md.append(f"| {'**all**' if route == 'all' else route} | " + " | ".join(cells) + " |")
    return md


def paired(rows: list[dict]) -> list[dict]:
    """McNemar on (route, seed) cells where both sources have a result; Holm over all pairs x scopes."""
    by = {
        (r["route"], r["seed"], r["source"]): r["status"] == "PASSED"
        for r in rows
        if r["completion"] is not None
    }
    out = []
    for a, b in PAIRS:
        for scope in ROUTES + ["all"]:
            keys = sorted({(rt, sd) for rt, sd, _ in by if scope in ("all", rt)})
            both = [
                (by[(rt, sd, a)], by[(rt, sd, b)])
                for rt, sd in keys
                if (rt, sd, a) in by and (rt, sd, b) in by
            ]
            if not both:
                continue
            x, y = zip(*both, strict=True)
            out.append({"pair": f"{a} vs {b}", "scope": scope, "n": len(both), "a_only": sum(p and not q for p, q in both),
                        "b_only": sum(q and not p for p, q in both), "p": mcnemar_exact(x, y)})  # fmt: skip
    for o, h in zip(out, holm([o["p"] for o in out]), strict=True):
        o["holm_p"] = h
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/carla/heldout"))
    a = ap.parse_args(argv)
    rows = load(a.runs)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    seeds = sorted({r["seed"] for r in rows})
    md = ["# SR-1 held-out CARLA matrix", "",
          f"{len(rows)} runs: {len(ROUTES)} routes x {len(SOURCES)} sources x seeds {seeds[0]}–{seeds[-1]}, run once "
          + "(a second try only after a CARLA server crash). NMPC + safety layer. PASSED = route complete, DS 100, no infraction.",
          "", "## Pass rate (k/n, Wilson 95 % CI, mean driving score)", "", *pass_table(rows), "",
          "## Paired comparison (McNemar exact, Holm-corrected over all rows)", "",
          "| pair | scope | n pairs | only first passes | only second passes | p | Holm p |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {o['pair']} | {o['scope']} | {o['n']} | {o['a_only']} | {o['b_only']} | {o['p']:.3f} | {o['holm_p']:.3f} |"
           for o in paired(rows)]  # fmt: skip
    md += [
        "",
        "## Runs that did not pass",
        "",
        "| run | status | completion | DS | infractions | tries | video |",
        "|---|---|---|---|---|---|---|",
    ]
    md += [f"| {r['route']}_{r['source']}_{r['seed']} | {r['status']} | {r['completion']} | {r['driving_score']} | {r['infractions']} | {r['tries']} | {'yes' if r['video'] else 'no'} |"
           for r in rows if r["status"] != "PASSED"]  # fmt: skip
    (a.out / "README.md").write_text("\n".join(md) + "\n")
    print(f"{len(rows)} runs -> {a.out}/README.md")


if __name__ == "__main__":
    main()
