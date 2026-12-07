"""Run the X8 final benchmark matrix (resumable; one JSON per episode).

  uv run python scripts/run_final_bench.py --backend litesim --out results/final/litesim --workers 8 --final
Smoke overrides (--cells, --families, --seeds START,N) are refused with --final or a held-out START.
"""

import argparse
import dataclasses
from pathlib import Path

from hybrid_av.eval.final_bench import (
    DEFAULT_MATRIX,
    Block,
    HeldoutSeedError,
    litesim_episode,
    load_matrix,
    parse_cell,
    refuse_heldout,
    run_matrix,
)

MAIN = ("A", "B", "F", "H")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("litesim", "carla"), required=True)
    ap.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--block", choices=("main", "rest"))
    ap.add_argument("--cells")
    ap.add_argument("--families")
    ap.add_argument("--seeds", help="START,N")
    a = ap.parse_args(argv)
    spec = load_matrix(a.matrix)
    if a.cells or a.families or a.seeds:
        if a.final:
            ap.error("smoke overrides (--cells/--families/--seeds) are refused with --final")
        start, n = map(int, a.seeds.split(",")) if a.seeds else (None, None)
        if a.seeds:
            try:
                refuse_heldout(range(start, start + n), reason=" (smoke override)")
            except HeldoutSeedError as e:
                ap.error(str(e))
        old = spec.plan[a.backend][0]
        blk = Block(
            tuple(map(parse_cell, a.cells.split(","))) if a.cells else old.cells,
            tuple(a.families.split(",")) if a.families else old.families,
            start if a.seeds else old.start,
            n if a.seeds else old.n,
        )
        spec = dataclasses.replace(spec, plan={**spec.plan, a.backend: (blk,)})
    if a.block:
        keep = lambda c: (c.config in MAIN) == (a.block == "main")
        blocks = tuple(
            dataclasses.replace(b, cells=tuple(filter(keep, b.cells))) for b in spec.plan[a.backend]
        )
        spec = dataclasses.replace(spec, plan={**spec.plan, a.backend: blocks})
    if a.backend == "carla":
        raise SystemExit("carla backend is wired in X8 Part B (server start/restart); not available here")
    rows = run_matrix(spec, a.backend, a.out, litesim_episode, a.workers, final=a.final)
    print(f"{len(rows)} episodes, {sum(r.crashed for r in rows)} crashed -> {a.out}")


if __name__ == "__main__":
    main()
