"""Prints one table row per metrics JSON. Refuses to compare runs whose machine, timing settings or warm-up
discard differ (control-1 4.7: no p50 without p99, no mixed settings)."""

import argparse
import json
from pathlib import Path

SAME = ("machine", "timing_settings", "discard")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics", nargs=2, type=Path)
    runs = [json.loads(p.read_text()) for p in ap.parse_args(argv).metrics]
    for k in SAME:
        if runs[0].get(k) != runs[1].get(k):
            raise SystemExit(f"refusing to compare: '{k}' differs: {runs[0].get(k)} vs {runs[1].get(k)}")
    print(f"{'controller':<14}{'p50_ms':>9}{'p99_ms':>9}{'p999_ms':>9}{'max_ms':>9}{'soft':>6}{'hard':>6}")
    for r in runs:
        print(
            f"{r['controller']:<14}{r['p50_ms']:>9.2f}{r['p99_ms']:>9.2f}{r['p999_ms']:>9.2f}{r['max_ms']:>9.2f}"
            f"{r.get('soft_misses', '-'):>6}{r.get('hard_misses', '-'):>6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
