"""Tables 1, 3, 4, 5 of benchmark-matrix.md section 7 and plots 1-10 from a bench dir.

Bench dir layout: rows.csv, traces/<method>__<family>__<seed>.npz, policies/<M>.pt, edits/<label>/summary.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hybrid_av.eval.benchmark import _bootstrap_ci
from hybrid_av.eval.plots import _m, load_rows, load_traces, render_all
from hybrid_av.eval.runner import POLICY_PERIOD
from hybrid_av.eval.stats import holm, mcnemar_exact, paired_bootstrap_ci, wilson_ci

OOD = ("wet_curve", "merge_deadlock")


def _md(head: list[str], body: list[list]) -> str:
    return (
        "\n".join(
            ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(map(str, r)) + " |" for r in body]
        )
        + "\n"
    )


def _cell(rows, m, fam, route_set=""):
    """Rows of one cell; the default route set (empty route_set) unless a route set is asked for."""
    return [
        r for r in rows
        if r["method"] == m and r["family"] == fam and not r["crashed"] and r.get("route_set", "") == route_set
    ]  # fmt: skip


def _mean(sel, col, nd=2):
    if not sel:
        return "-"
    x = np.array([r[col] for r in sel], float)
    lo, hi = _bootstrap_ci(x)
    return f"{x.mean():.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _rate(sel):
    if not sel:
        return "-"
    k = sum(1 - r["failed"] for r in sel)
    lo, hi = wilson_ci(int(k), len(sel))
    return f"{k / len(sel):.2f} [{lo:.2f}, {hi:.2f}]"


def _pair(rows, a, b, fam, route_set=""):
    """Seed-aligned (DS, success) arrays; a seed crashed for either method is dropped (protocol step 3)."""
    ra, rb = ({r["seed"]: r for r in _cell(rows, m, fam, route_set)} for m in (a, b))
    s = sorted(ra.keys() & rb.keys())
    if not s:
        return None
    f = lambda d, k: np.array([d[i][k] for i in s], float)
    return f(ra, "driving_score"), f(rb, "driving_score"), 1 - f(ra, "failed"), 1 - f(rb, "failed")


def table1(rows, traces):
    body = []
    for m in dict.fromkeys(r["method"] for r in rows):
        sel = _cell(rows, m, "nominal")
        if not sel:
            continue
        ms = np.concatenate(
            [t["solve_ms"] for (mm, f, _), t in traces.items() if mm == m and f == "nominal"] or [[np.nan]]
        )
        body.append([m, len(sel), _mean(sel, "cross_track_rmse", 3), f"{np.nanpercentile(ms, 50):.1f} / {np.nanpercentile(ms, 99):.1f}",
                     f"{max(r['max_lat_accel_ratio'] for r in sel):.2f}", _mean(sel, "route_completion", 3), _mean(sel, "driving_score", 1)])  # fmt: skip
    return "Targets: C1 < 0.12 m, C4 p99 < 20 ms, C6 <= 1.0, A0 = 1, A1 > 90.\n\n" + _md(
        ["method", "n", "C1 cross-track RMSE [m]", "C4 solve p50 / p99 [ms]", "C6 max lat ratio", "A0 completion", "A1 DS"], body)  # fmt: skip


def table3(rows):
    body = []
    for m in dict.fromkeys(r["method"] for r in rows):
        n, w, g = (_cell(rows, m, f) for f in ("nominal", *OOD))
        body.append([m, _mean(n, "driving_score", 1), _mean(n, "route_completion", 3), sum(r["collisions"] for r in n),
                     _rate(w), _mean(w, "max_lat_accel_ratio"), _mean(w, "slack_friction_steps", 1),
                     _rate(g), _mean(g, "duration", 1), _mean(g, "slack_friction_steps", 1)])  # fmt: skip
    return _md(["method", "nom DS", "nom A0", "nom collisions", "wet A4", "wet lat ratio", "wet A6", "merge A4", "merge time [s]", "merge A6"], body)  # fmt: skip


def table4(bench: Path):
    body = []
    for p in sorted((bench / "edits").glob("*/summary.json")):
        s = json.loads(p.read_text())
        d, e = s.get("diff") or {}, s.get("env_steps", {})
        body.append([p.parent.name, s["accepted"], d.get("n_changed", "-"), f"{100 * d['fraction_changed']:.2f} %" if d else "-",
                     f"{d['l2_delta']:.3f}" if d else "-", d.get("per_tensor", "-"), s["iterations"], s.get("usage", {}),
                     (e.get("gates", 0) + e.get("rollouts", 0)) // POLICY_PERIOD])  # fmt: skip
    return _md(["edit", "accepted", "n_changed", "A2", "l2_delta", "per-tensor", "iterations", "LLM usage", "B_edit [policy steps]"], body)  # fmt: skip


def table5(rows, bench: Path):
    """H1-H8; Holm over the six confirmatory p-values (H3, H6, H8; wet and merge), a missing test entering with p = 1.

    Summary statistic (benchmark-matrix section 5): binary outcomes (H3, H6, H8) use the paired mean difference,
    continuous driving scores (H5, H8 retention) the paired median difference."""
    r5: list[dict] = []

    def add(h, fam, stat, p=None, eff="-", verdict="not run", conf=False):
        r5.append({"h": h, "fam": fam, "stat": stat, "p": p, "eff": eff, "verdict": verdict, "conf": conf})

    def succ(m, fam):
        sel = _cell(rows, m, fam)
        return (sum(1 - r["failed"] for r in sel) / len(sel)) if sel else None

    for fam in OOD:  # H1
        s = succ("M0", fam)
        add("H1", fam, "M0 success " + (f"{s:.2f}" if s is not None else "-"),
            verdict="not run" if s is None else "supported" if s <= 0.5 else "refuted" if s >= 0.8 else "inconclusive")  # fmt: skip
    w = {m: _cell(rows, m, "wet_curve") for m in ("M0", "M1")}  # H2
    if all(w.values()):
        frac = {
            m: np.mean([r["max_lat_accel_ratio"] <= 1.0 and r["collisions"] == 0 for r in v])
            for m, v in w.items()
        }
        add("H2", "wet_curve", "safe-seed share " + ", ".join(f"{m} {v:.2f}" for m, v in frac.items()),
            verdict="supported" if min(frac.values()) >= 0.95 else "refuted")  # fmt: skip
    else:
        add("H2", "wet_curve", "-")
    for fam in OOD:  # H3, H6: M3 vs M0, M5
        for h, ref in (("H3", "M0"), ("H6", "M5")):
            pr = _pair(rows, _m("M3", fam), _m(ref, fam), fam)
            if pr is None:
                add(h, fam, f"M3 vs {ref}", conf=True)
                continue
            _, _, a, b = pr
            m, lo, hi = paired_bootstrap_ci(a, b, stat=np.mean)
            add(h, fam, f"McNemar M3 {a.mean():.2f} vs {ref} {b.mean():.2f}", mcnemar_exact(a, b), f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                "pending", True)  # fmt: skip
    ed = [json.loads(p.read_text()) for p in sorted((bench / "edits").glob("M3_*/summary.json"))]  # H4
    fr = [e["diff"]["fraction_changed"] for e in ed if e.get("diff")]
    add("H4", "-", f"A2 max {100 * max(fr):.2f} %" if fr else "-", verdict="not run" if not fr else "supported" if max(fr) < 0.035 else "refuted")  # fmt: skip
    for fam in OOD:  # H5, one row per edit (non-inferiority claim, not in the Holm family)
        pr = _pair(rows, _m("M3", fam), "M0", "nominal")
        if pr:
            a, b = pr[0], pr[1]
            ratio, (m, lo, hi) = a.mean() / b.mean(), paired_bootstrap_ci(a, b)
            add("H5", f"nominal ({fam})", f"A3 {100 * ratio:.1f} %, DS diff lower bound {lo:+.1f}", eff=f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]",
                verdict="supported" if ratio >= 0.95 and lo >= -5 else "refuted")  # fmt: skip
        else:
            add("H5", f"nominal ({fam})", "-")
    for fam in OOD:  # H7 (exploratory)
        pr = _pair(rows, _m("M3", fam), _m("M4", fam), fam)
        add("H7", fam, "M3 vs M4 success" + (f" {pr[2].mean():.2f} vs {pr[3].mean():.2f}" if pr else ""),
            verdict="not run" if not pr else "supported (exploratory)" if pr[2].mean() >= pr[3].mean() else "not supported (exploratory)")  # fmt: skip
    for fam in OOD:  # H8: non-inferiority of M3 vs M6a, superiority of M6a as the refutation
        pr = _pair(rows, _m("M3", fam), _m("M6a", fam), fam)
        if pr is None:
            add("H8", fam, "M3 vs M6a", conf=True)
            continue
        _, _, a, b = pr
        m, lo, hi = paired_bootstrap_ci(a, b, stat=np.mean)
        add("H8", fam, f"M3 - M6a success lower bound {lo:+.2f} (> -0.10)", mcnemar_exact(b, a), f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
            "pending", True)  # fmt: skip
        nom = _pair(
            rows, _m("M3", fam), _m("M6a", fam), "nominal"
        )  # second condition of H8: retention lower bound > -5 DS points
        r5[-1]["ni"] = lo > -0.10 and nom is not None and paired_bootstrap_ci(nom[0], nom[1])[1] > -5
        r5[-1]["m6a_better"] = b.mean() > a.mean()
    conf = [r for r in r5 if r["conf"]]
    for r, hp in zip(conf, holm([1.0 if r["p"] is None else r["p"] for r in conf])):
        r["holm"] = hp
        if r["p"] is None:
            continue
        sig = hp < 0.05
        if r["h"] == "H8":
            r["verdict"] = (
                "refuted (M6a better)"
                if sig and r["m6a_better"]
                else "supported (non-inferior)"
                if r["ni"]
                else "not shown"
            )
        else:
            better = float(r["eff"].split()[0]) > 0
            r["verdict"] = "supported" if sig and better else "not significant"
    body = [[r["h"], r["fam"], r["stat"], "-" if r["p"] is None else f"{r['p']:.4f}", f"{r['holm']:.4f}" if "holm" in r else "-", r["eff"], r["verdict"]] for r in r5]  # fmt: skip
    return _md(["claim", "scenario", "statistic", "raw p", "Holm p", "effect [CI]", "verdict"], body)


def report(bench: Path, out: Path, plots: bool = True):
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(bench)
    texts = {1: table1(rows, load_traces(bench)), 3: table3(rows), 4: table4(bench), 5: table5(rows, bench)}
    for i, t in texts.items():
        (out / f"table{i}.md").write_text(t)
    if plots:
        render_all(bench, out / "plots")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--litesim", type=Path, help="second bench dir; tables only, written to OUT/litesim")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    report(a.bench, a.out)
    if a.litesim:
        report(a.litesim, a.out / "litesim", plots=False)


if __name__ == "__main__":
    main()
