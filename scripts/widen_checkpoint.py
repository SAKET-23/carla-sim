"""Widen a PointPillars checkpoint with zero-initialised paint columns at positions 4..3+extra."""

import argparse
from pathlib import Path

from hybrid_av.perception.pillars import widen_checkpoint


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--extra", type=int, default=9)
    a = ap.parse_args(argv)
    widen_checkpoint(a.src, a.dst, a.extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
