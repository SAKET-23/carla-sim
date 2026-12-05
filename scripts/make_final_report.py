"""Final benchmark report: tables, statistics and plots.

uv run python scripts/make_final_report.py --litesim results/final/litesim --carla results/final/carla --out results/final/report
"""

import argparse
from pathlib import Path

from hybrid_av.eval.final_bench import DEFAULT_MATRIX, load_matrix
from hybrid_av.eval.final_report import write_report

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--litesim", type=Path)
    ap.add_argument("--carla", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    ap.add_argument("--targets", type=Path, default=ROOT / "configs/eval/targets.yaml")
    a = ap.parse_args(argv)
    dirs = {b: d for b, d in (("litesim", a.litesim), ("carla", a.carla)) if d}
    write_report(dirs, a.out, load_matrix(a.matrix), a.targets, ROOT / "results")
    print(f"report -> {a.out}")


if __name__ == "__main__":
    main()
