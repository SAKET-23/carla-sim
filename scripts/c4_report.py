"""C4 sensor-load table: reads <root>/<load>/ (trace.npz, cpu_stat_before/after.txt of c4_sensors.sh), prints markdown."""

import argparse
import re
from pathlib import Path

import numpy as np

LOADS = ("none", "cameras", "lidar_radar", "full")
HOLD, FALLBACK = 4, (2, 3)  # mpc_status codes, eval/runner.py


def cpu_stat(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in re.findall(r"^(\w+) (\d+)$", path.read_text(), re.MULTILINE)}


def load_row(d: Path) -> dict:
    """Pools every run in `d` (one subdirectory per run: the two cpu.stat copies, the trace below it)."""
    solve, tick, st, thr, thr_us = [], [], [], 0, 0
    for run in sorted(p.parent for p in d.glob("*/cpu_stat_before.txt")):
        tr = np.load(next(run.rglob("trace.npz")))  # run_scenario writes it in a subdirectory of --out
        st.append(tr["mpc_status"])
        solve.append(tr["solve_ms"])
        tick.append(tr["tick_ms"] if "tick_ms" in tr else np.full(len(tr["solve_ms"]), np.nan))
        b, a = cpu_stat(run / "cpu_stat_before.txt"), cpu_stat(run / "cpu_stat_after.txt")
        thr += a.get("nr_throttled", 0) - b.get("nr_throttled", 0)
        thr_us += a.get("throttled_usec", 0) - b.get("throttled_usec", 0)
    st, solve, tick = (np.concatenate(x) for x in (st, solve, tick))
    live = st != HOLD
    tk = tick[np.isfinite(tick)]
    return {
        "ticks": len(st), "p50": np.percentile(solve[live], 50), "p99": np.percentile(solve[live], 99),
        "tick_p99": np.percentile(tk, 99) if len(tk) else np.nan, "hold": np.mean(~live),
        "fallback": np.mean(np.isin(st, FALLBACK)), "nr_throttled": thr, "throttled_ms": thr_us / 1e3,
    }  # fmt: skip


def table(root: Path) -> str:
    out = [
        "| load | ticks | solve p50 ms | solve p99 ms | tick wall p99 ms | hold | fallback | nr_throttled | throttled ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for load in LOADS:
        if not (root / load).is_dir():
            continue
        r = load_row(root / load)
        out.append(
            f"| {load} | {r['ticks']} | {r['p50']:.1f} | {r['p99']:.1f} | {r['tick_p99']:.1f} | {r['hold']:.1%} | "
            f"{r['fallback']:.1%} | {r['nr_throttled']} | {r['throttled_ms']:.0f} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=Path("/workspace/runs/c4_sensors"))
    print(table(ap.parse_args().root))
