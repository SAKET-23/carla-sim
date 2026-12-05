"""Render the README results block from result files only (no typed numbers).

render_readme_results.py            rewrite the block between the markers in README.md
render_readme_results.py --check    exit 1 if README.md differs from the rendered block
"""

import argparse
import json
import sys
from pathlib import Path

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
NOT_MEASURED = "not measured yet"
HEAD = "| metric | target | measured | status | evidence |\n| --- | --- | --- | --- | --- |"
# capability -> result directories holding experiment json files (exp, title, bar, verdict, checks)
CAPABILITIES = {
    "Tracking and prediction": ["x3/tracking", "x3/prediction"],
    "Mapping": ["x3/mapping"],
}
STATUS = {"pass": "PASSED", "fail": "MISSED", "theoretical": "theoretical"}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _link(results: Path, path: Path) -> str:
    rel = f"{results.name}/{path.relative_to(results).as_posix()}"
    return f"[{path.name}]({rel})"


def _experiment_rows(results: Path, dirs: list[str]) -> list[str]:
    rows = []
    for d in dirs:
        for f in sorted((results / d).glob("*.json")):
            data = _load(f)
            if not isinstance(data, dict) or "verdict" not in data:
                continue
            checks = data.get("checks", [])
            bad = next((c for c in checks if c.get("outcome") in ("FAILED", "THEORETICAL FAILURE")), None)
            outcomes = {c.get("outcome") for c in checks}
            verdict = data["verdict"]
            if verdict == "fail" and "FAILED" not in outcomes and "THEORETICAL FAILURE" in outcomes:
                verdict = "theoretical"  # the bar cannot be met by construction
            if bad:
                measured = f"{bad['value']} ({bad['name']})"
            else:
                measured = f"all {len(checks)} checks" if verdict == "pass" else "see evidence"
            md = f.with_suffix(".md")
            rows.append(
                f"| {data['title']} ({data['exp']}) | {data.get('bar', '')} | {measured} "
                f"| {STATUS.get(verdict, verdict)} | {_link(results, md if md.exists() else f)} |"
            )
    return rows


def _planning_rows(results: Path) -> list[str]:
    # x2 files carry no verdict field; list each as reported evidence, no invented status
    return [
        f"| {f.stem} | - | see file | reported | {_link(results, f)} |"
        for f in sorted((results / "litesim/x2").glob("*.json"))
    ]


def _table(head: str, rows: list[str], empty_cols: int) -> str:
    if not rows:
        rows = ["| " + " | ".join([NOT_MEASURED] + ["-"] * (empty_cols - 1)) + " |"]
    return "\n".join([head, *rows])


def _ci(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{m['mean']:.3g} [{lo:.3g}, {hi:.3g}]"


def _litesim_heldout(results: Path) -> str:
    path = results / "litesim/heldout/summary.json"
    summary = _load(path)
    head = (
        "| method | family | runs | driving score | completion | collisions (all) | off-road |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    rows = [
        f"| {m} | {fam} | {c['n']} | {_ci(c['driving_score'])} | {_ci(c['route_completion'])} "
        f"| {c['collisions_total']} | {_ci(c['off_road'])} |"
        for m, fams in (summary or {}).items()
        for fam, c in fams.items()
    ]
    return _table(head, rows, 7)


def _x7_baseline(results: Path) -> str:
    path = results / "x7/e4_baseline.md"
    head = "| family | shipped policy pass | shipped at-fault | neutral pass | neutral at-fault |\n| --- | --- | --- | --- | --- |"
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("|") and len(cells) == 5 and "/" in cells[3] + cells[4] + cells[1]:
            rows.append(f"| {cells[0]} | {cells[3]} | {cells[4]} | {cells[1]} | {cells[2]} |")
    return _table(head, rows, 5)


def _control(results: Path) -> str:
    data = _load(results / "control/f301_l2.json")
    rows = []
    if data:
        w = data[data["winner"]]
        bar = data["bar_max_cross_track_m"]
        ok = w["max_cross_track_m"] < bar and w["lane_departures"] == 0
        rows.append(
            f"| L2 steering, max cross-track ({data['winner']}) | < {bar} m, 0 lane departures "
            f"| {w['max_cross_track_m']:.2f} m, {w['lane_departures']} departures "
            f"| {'PASSED' if ok else 'MISSED'} | {_link(results, results / 'control/f301_l2.json')} |"
        )
    return _table(HEAD, rows, 5)


def _slam(results: Path) -> str:
    path = results / "slam/public/README.md"
    head = "| dataset | sequence | method | ATE unaligned (m) | RPE (% per 100 m) | outcome |\n| --- | --- | --- | --- | --- | --- |"
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        c = [x.strip() for x in line.strip("|").split("|")]
        if line.startswith(("| KITTI", "| Spires")):
            rows.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[5]} | {c[9]} |")
    return _table(head, rows, 6)


def _carla_heldout(results: Path) -> str:
    report = results / "final/carla/report"
    head = "| run | status | evidence |\n| --- | --- | --- |"
    if (report / "summary.json").exists():
        row = f"| CARLA reduced matrix | measured | {_link(results, report / 'summary.json')} |"
    else:
        row = f"| CARLA reduced matrix | {NOT_MEASURED} | - |"
    return f"{head}\n{row}"


def render(results_dir: Path) -> str:
    r = Path(results_dir)
    parts = ["### Results by capability", "**Planning**", _table(HEAD, _planning_rows(r), 5)]
    for cap, dirs in CAPABILITIES.items():
        parts += [f"**{cap}**", _table(HEAD, _experiment_rows(r, dirs), 5)]
    parts += ["**Control**", _control(r), "**Localisation (public datasets, not our rig)**", _slam(r)]
    parts += [
        "### Final benchmark",
        "**LiteSim held-out seeds (100000-100049), run once.** Collisions are all collisions, not at-fault.",
        _litesim_heldout(r),
        "**CARLA held-out seeds (reduced matrix).**",
        _carla_heldout(r),
        "### Development-seed baseline (LiteSim, seeds 50000-50049, not held-out)",
        _x7_baseline(r),
    ]
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args()
    text = a.readme.read_text()
    head, _, rest = text.partition(BEGIN)
    _, sep, tail = rest.partition(END)
    if not sep:
        print(f"markers {BEGIN} / {END} not found in {a.readme}", file=sys.stderr)
        return 1
    new = f"{head}{BEGIN}\n{render(a.results)}\n{END}{tail}"
    if a.check:
        if new != text:
            print(f"{a.readme} is out of date: run make readme", file=sys.stderr)
            return 1
        return 0
    a.readme.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
