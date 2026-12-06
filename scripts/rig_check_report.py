"""Result table of a rig check run (X0 A17): rig_check_report.py --in DIR --out table.md.

DIR holds <case>.json from rig_check_probe.py and ladder/<profile>.json (the bridge result file, or {"error": ...}).
ticks/s of a ladder row is 1000 / (p50 step + p50 publish + p50 wait) from the bridge's phase_summary. The sum of three p50s
is not the p50 of the total tick time (skewed phases make it differ); read it as an estimate, the phase columns are exact.
"""

import argparse
import json
from pathlib import Path

ORDER = [
    "none",
    "v1_full",
    "v2_base",
    "v2_stereo",
    "v2_labels",
    "v2_nav",
    "v2_radars",
    "v2_full",
    "slam_capture",
]


def _load(d: Path, pattern: str):
    out = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob(pattern))}
    return {k: v for k, v in out.items() if isinstance(v, dict)}  # geolocation_pairs.json is a list


def _ticks(r):
    ph = r.get("phase_summary", {}).get("phases", {})
    ms = sum(ph.get(k, {}).get("p50", 0.0) for k in ("step", "publish", "wait"))
    return 1000.0 / ms if ms else None


def _dt_line(cases) -> str:
    if "lidar" not in cases:
        return "dt: undecided (no lidar case)"
    ok = cases["lidar"].get("pass") is True and cases.get("imu", {"pass": True}).get("pass") is True
    return "capture dt = 0.005 holds" if ok else "capture dt = 0.01 (fallback: 72 degree wedges, 5 per sweep)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.src)
    cases, ladder = _load(d, "*.json"), _load(d / "ladder", "*.json")
    names = sorted(ladder, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))
    lines = [
        "## Ladder",
        "",
        "| profile | ticks/s | step p50 ms | publish p50 ms | wait p50 ms | note |",
        "|---|---|---|---|---|---|",
    ]
    rows = {}
    for n in names:
        r = ladder[n]
        t, ph = _ticks(r), r.get("phase_summary", {}).get("phases", {})
        rows[n] = t
        cell = [f"{ph.get(k, {}).get('p50', float('nan')):.1f}" for k in ("step", "publish", "wait")]
        lines.append(
            f"| {n} | {'-' if t is None else f'{t:.1f}'} | {' | '.join(cell)} | {'error=' + str(r['error']) if 'error' in r else ('world ticks/s = %.1f (10 per step)' % (t * 10) if n == 'slam_capture' and t else '')} |"
        )
    lines += ["", "## Cases", "", "| case | pass | detail |", "|---|---|---|"]
    for n, r in cases.items():
        flag = "pass" if r.get("pass") is True else "FAIL"
        detail = (
            f"error={r['error']}"
            if "error" in r
            else ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("case", "pass", "rows", "pairs"))
        )
        lines.append(f"| {n} | {flag} | {detail} |")
    lines += ["", _dt_line(cases)]
    for n in sorted((n for n in names if rows[n]), key=lambda k: rows[k])[:2]:  # the two slowest rows
        lines += ["", f"### publish by sensor: {n}", "", "| sensor | p50 ms | p99 ms |", "|---|---|---|"]
        for s, v in ladder[n]["phase_summary"].get("publish_by_sensor", {}).items():
            lines.append(f"| {s} | {v['p50']:.1f} | {v['p99']:.1f} |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
