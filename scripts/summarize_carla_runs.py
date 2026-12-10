"""One CSV row per CARLA run folder: python scripts/summarize_carla_runs.py RUNS_DIR [--out runs.csv].

RUNS_DIR holds <group>/<run>/ folders, each with metrics.json and an optional meta.json (pod, controller,
safety, junction_gap, sensors, planner, start_utc, no_metrics: facts the metrics file does not carry).
PASSED means the route is complete (completion >= 0.999), driving score 100 and no infraction counted.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

DT = 0.05  # CARLA step in every run; n_steps = duration / DT (equals the length of the trace solve_ms)
POLICY_HASH = {"9c138d3a": "base", "74e2c4e7": "edited"}  # policy_hash prefixes seen in these runs
COLS = ["run", "date", "seed", "family", "route_set", "source", "policy", "controller", "safety", "junction_gap",
        "planner", "completion", "driving_score", "infractions", "mpc_p50_ms", "mpc_p99_ms", "n_steps", "status",
        "pod", "sensors"]  # fmt: skip


def route_set(name: str, family: str) -> str:
    n = name.lower()
    if "town10hd" in n:
        return "Town10HD"
    if "highway" in n:
        return "highway"
    if "hard" in n:
        return "hard wet curve"
    return {"nominal": "Town01", "wet_curve": "wet curve", "merge_deadlock": "Town03 junction"}.get(
        family, family
    )


def is_pass(m: dict) -> bool:
    return (
        m["route_completion"] >= 0.999 and m["driving_score"] >= 99.95 and not any(m["infractions"].values())
    )


def row(run_dir: Path, root: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    name = run_dir.name
    r = dict.fromkeys(COLS, "not recorded")
    r["run"] = str(run_dir.relative_to(root))
    for k in ("controller", "safety", "planner", "pod", "sensors"):
        r[k] = meta.get(k, "not recorded")
    r["junction_gap"] = meta.get("junction_gap", "no")
    t = meta.get("start_utc")
    r["date"] = f"{t[:4]}-{t[4:6]}-{t[6:8]}" if t else meta.get("date", "not recorded")
    if not (run_dir / "metrics.json").exists():
        r["status"] = "NO RESULT"
        r["seed"] = name.rsplit("_", 1)[-1].rstrip("r")
        r["family"] = name.rsplit("_", 1)[0]
        return r
    raw = json.loads((run_dir / "metrics.json").read_text())
    m = raw.get("episode", raw)  # evidence-drive runs nest the episode metrics
    h = m.get("policy_hash", "")[:8]
    r["source"] = "policy" if h else ("expert" if "expert" in str(run_dir) else "not recorded")
    r["policy"] = POLICY_HASH.get(h, "n/a" if not h else h)
    r["seed"], r["family"] = m["seed"], m["scenario"]
    r["route_set"] = route_set(name, m["scenario"])
    r["completion"] = round(m["route_completion"], 3)
    r["driving_score"] = round(m["driving_score"], 1)
    inf = {k: v for k, v in m["infractions"].items() if v}
    r["infractions"] = ";".join(f"{k}={v}" for k, v in inf.items()) or "none"
    r["mpc_p50_ms"], r["mpc_p99_ms"] = round(m["mpc_solve_ms_p50"], 1), round(m["mpc_solve_ms_p99"], 1)
    r["n_steps"] = round(m["duration"] / DT)
    r["status"] = "PASSED" if is_pass(m) else "FAILED"
    return r


def summarize(root: Path) -> list[dict]:
    dirs = sorted(
        {p.parent for p in root.rglob("meta.json")} | {p.parent for p in root.rglob("metrics.json")}
    )
    return [row(d, root) for d in dirs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default: stdout)")
    a = ap.parse_args()
    rows = summarize(a.runs_dir)
    f = a.out.open("w", newline="") if a.out else sys.stdout
    w = csv.DictWriter(f, COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if a.out:
        f.close()


if __name__ == "__main__":
    main()
