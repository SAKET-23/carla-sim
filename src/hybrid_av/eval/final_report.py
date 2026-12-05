"""X8 A3: tables, statistics and plots of the final benchmark (Plan X8 Task A3). Statistics come from eval/stats.py."""

import csv
import json
import math
import operator
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hybrid_av.eval import stats
from hybrid_av.eval.final_bench import HELDOUT_MIN, FinalRow, MatrixSpec, _tag

_HARDWARE = {"litesim": "Mac, CPU (LiteSim, logic only)", "carla": "RunPod GPU pod, CARLA 0.9.16"}
_CMP = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}


def load_rows(run_dir: Path) -> list[FinalRow]:
    rows = [FinalRow(**json.loads(p.read_text())) for p in sorted(Path(run_dir).glob("episodes/*/*/*.json"))]
    for r in rows:
        if r.seed < HELDOUT_MIN:
            raise ValueError(f"seed {r.seed} < {HELDOUT_MIN}: not a held-out episode ({r.config}/{r.family})")
    return rows


def _label(r: FinalRow) -> str:
    return f"{r.config}/{r.variant}" if r.variant else r.config


def _ds(rows, stat=np.mean):
    return stats.paired_bootstrap_ci([r.driving_score for r in rows], np.zeros(len(rows)), stat=stat)


def cell_table(rows: list[FinalRow], spec: MatrixSpec) -> list[dict]:
    order = {c.label: i for i, c in enumerate(spec.cells)}
    keys = sorted({(r.backend, _label(r), r.family) for r in rows}, key=lambda k: (k[0], order[k[1]], k[2]))
    out = []
    for backend, cell, fam in keys:
        grp = [r for r in rows if (r.backend, _label(r), r.family) == (backend, cell, fam)]
        ok = [r for r in grp if not r.crashed]
        k = sum(r.success for r in ok)
        d = {"backend": backend, "cell": cell, "family": fam, "n": len(ok), "n_crashed": len(grp) - len(ok),
             "successes": k, "wilson": None, "at_fault": sum(r.at_fault for r in ok),
             "unavoidable": sum(r.unavoidable for r in ok), "ds_mean": None, "ds_ci": None}  # fmt: skip
        if ok:
            d["wilson"] = list(stats.wilson_ci(k, len(ok)))
            m, lo, hi = _ds(ok)
            d["ds_mean"], d["ds_ci"] = m, [lo, hi]
        out.append(d)
    return out


def _pair_row(backend, a, b, scope, units_a, units_b):
    both = units_a.keys() & units_b.keys()
    clean = sorted(u for u in both if not units_a[u].crashed and not units_b[u].crashed)
    ra, rb = [units_a[u] for u in clean], [units_b[u] for u in clean]
    d = {"backend": backend, "pair": f"{a.label}-{b.label}", "scope": scope, "n_pairs": len(clean),
         "dropped": len(both) - len(clean), "a_only": sum(x.success and not y.success for x, y in zip(ra, rb)),
         "b_only": sum(y.success and not x.success for x, y in zip(ra, rb)), "mcnemar_p": None, "holm_p": None,
         "confirmatory": scope == "pooled", "ds_diff_median": None, "ds_diff_ci": None}  # fmt: skip
    if clean:
        d["mcnemar_p"] = stats.mcnemar_exact([x.success for x in ra], [y.success for y in rb])
        m, lo, hi = stats.paired_bootstrap_ci([y.driving_score for y in rb], [x.driving_score for x in ra])
        d["ds_diff_median"], d["ds_diff_ci"] = m, [lo, hi]
    return d


def paired_table(rows: list[FinalRow], spec: MatrixSpec) -> list[dict]:
    """Unit of a pair is (family, seed); pooled rows are confirmatory (Holm within backend), per-family exploratory."""
    out = []
    for backend in sorted({r.backend for r in rows}):
        by = {}
        for r in rows:
            if r.backend == backend:
                by.setdefault(_label(r), {})[(r.family, r.seed)] = r
        pooled = []
        for a, b in spec.pairs[backend]:
            if a.label not in by or b.label not in by:
                continue
            pooled.append(_pair_row(backend, a, b, "pooled", by[a.label], by[b.label]))
            for fam in spec.families:
                ua = {u: r for u, r in by[a.label].items() if u[0] == fam}
                ub = {u: r for u, r in by[b.label].items() if u[0] == fam}
                if ua and ub:
                    out.append(_pair_row(backend, a, b, fam, ua, ub))
        live = [p for p in pooled if p["mcnemar_p"] is not None]
        for p, h in zip(live, stats.holm([p["mcnemar_p"] for p in live]), strict=True):
            p["holm_p"] = h
        out += pooled
    return out


def target_table(results_root: Path, targets_yaml: Path) -> list[dict]:
    out = []
    for t in yaml.safe_load(Path(targets_yaml).read_text()):
        path, _, key = t["source"].partition("#")
        measured = None
        try:
            measured = json.loads((Path(results_root).parent / path).read_text())[key]
        except (OSError, KeyError, ValueError):
            pass
        status = "not measured" if measured is None else ("met" if _CMP[t["comparator"]](measured, t["target"]) else "MISSED")  # fmt: skip
        out.append({"area": t["area"], "metric": t["metric"], "target": f"{t['comparator']} {t['target']}",
                    "measured": measured, "status": status})  # fmt: skip
    return out


def _csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()} for r in rows)


def _fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _plots(cells, pairs, targets, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cs, fams = sorted({(c["backend"], c["cell"]) for c in cells}), sorted({c["family"] for c in cells})
    lo = np.full((len(cs), len(fams)), np.nan)
    for c in cells:
        if c["wilson"]:
            lo[cs.index((c["backend"], c["cell"])), fams.index(c["family"])] = c["wilson"][0]
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(fams), 1 + 0.4 * len(cs)))
    ax.imshow(lo, vmin=0, vmax=1, cmap="viridis")
    for i in range(len(cs)):
        for j in range(len(fams)):
            ax.text(j, i, "n/a" if np.isnan(lo[i, j]) else f"{lo[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")  # fmt: skip
    ax.set_xticks(range(len(fams)), fams, rotation=90, fontsize=6)
    ax.set_yticks(range(len(cs)), [f"{b}:{c}" for b, c in cs], fontsize=6)
    ax.set_title("success, Wilson lower bound")
    fig.tight_layout()
    fig.savefig(out / "success_heatmap.png", dpi=110)
    plt.close(fig)
    pp = [p for p in pairs if p["scope"] == "pooled" and p["ds_diff_median"] is not None]
    fig, ax = plt.subplots(figsize=(6, 1 + 0.4 * len(pp)))
    for i, p in enumerate(pp):
        ax.errorbar(p["ds_diff_median"], i, xerr=[[p["ds_diff_median"] - p["ds_diff_ci"][0]], [p["ds_diff_ci"][1] - p["ds_diff_median"]]], fmt="o")  # fmt: skip
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(range(len(pp)), [f"{p['backend']}:{p['pair']}" for p in pp], fontsize=7)
    ax.set_xlabel("median paired driving-score difference (second minus first)")
    fig.tight_layout()
    fig.savefig(out / "pairs_forest.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    tot = [sum(c["at_fault"] for c in cells if (c["backend"], c["cell"]) == k) for k in cs]
    ax.bar(range(len(cs)), tot)  # zero is drawn as an empty bar with its label
    for i, v in enumerate(tot):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(cs)), [f"{b}:{c}" for b, c in cs], rotation=90, fontsize=6)
    ax.set_ylabel("at-fault collisions")
    fig.tight_layout()
    fig.savefig(out / "at_fault_bar.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 1 + 0.3 * len(targets)))
    ax.axis("off")
    ax.table(cellText=[[t["metric"], t["target"], _fmt(t["measured"]), t["status"]] for t in targets],
             colLabels=["metric", "target", "measured", "status"], loc="center", fontsize=6)  # fmt: skip
    fig.savefig(out / "targets.png", dpi=110)
    plt.close(fig)


def write_report(
    run_dirs: dict[str, Path], out_dir: Path, spec: MatrixSpec, targets_yaml: Path,
    results_root: Path = Path("results"),
) -> None:  # fmt: skip
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for b in ("litesim", "carla") if b in run_dirs for r in load_rows(run_dirs[b])]
    cells, pairs, targets = (
        cell_table(rows, spec),
        paired_table(rows, spec),
        target_table(results_root, targets_yaml),
    )
    _csv(out / "cells.csv", cells)
    _csv(out / "pairs.csv", pairs)
    _csv(out / "targets.csv", targets)
    tag = _tag() or "none"
    md = ["# Final benchmark", ""]
    for b in ("litesim", "carla"):
        if b not in run_dirs:
            md += [f"{b.upper()}: not run", ""]
            continue
        rb = [r for r in rows if r.backend == b]
        modes = ", ".join(sorted({r.obs_mode for r in rb}))
        md += [f"## {b}", f"backend {b}, obs_mode {modes}, runs {len(rb)}, hardware {_HARDWARE[b]}", ""]
        md += ["| cell | family | n | crashed | success [Wilson 95%] | at-fault | unavoidable | driving score [CI] |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c in [c for c in cells if c["backend"] == b]:
            w = "n/a" if c["wilson"] is None else f"{c['successes']}/{c['n']} [{_fmt(c['wilson'][0])}, {_fmt(c['wilson'][1])}]"  # fmt: skip
            ds = "n/a" if c["ds_ci"] is None else f"{_fmt(c['ds_mean'], 1)} [{_fmt(c['ds_ci'][0], 1)}, {_fmt(c['ds_ci'][1], 1)}]"  # fmt: skip
            md.append(f"| {c['cell']} | {c['family']} | {c['n']} | {c['n_crashed']} | {w} | {c['at_fault']} | {c['unavoidable']} | {ds} |")  # fmt: skip
        md += ["", f"seeds {min(r.seed for r in rb)}-{max(r.seed for r in rb)}, freeze tag {tag}", ""]
        md += ["| pair | scope | n_pairs | dropped (crash) | a_only | b_only | McNemar p | Holm p | kind |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for p in [p for p in pairs if p["backend"] == b]:
            kind = "confirmatory" if p["confirmatory"] else "exploratory"
            md.append(f"| {p['pair']} | {p['scope']} | {p['n_pairs']} | {p['dropped']} | {p['a_only']} | {p['b_only']} | {_fmt(p['mcnemar_p'])} | {_fmt(p['holm_p'])} | {kind} |")  # fmt: skip
        md.append("")
    md += ["## Targets", "| area | metric | target | measured | status |", "|---|---|---|---|---|"]
    md += [
        f"| {t['area']} | {t['metric']} | {t['target']} | {_fmt(t['measured'])} | {t['status']} |"
        for t in targets
    ]
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps({"freeze_tag": tag, "runs": {b: sum(r.backend == b for r in rows) for b in run_dirs}, "cells": cells, "pairs": pairs, "targets": targets}, indent=1))  # fmt: skip
    _plots(cells, pairs, targets, out / "plots")
