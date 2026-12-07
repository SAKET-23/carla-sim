"""D8: choose the IMM noise design (nested Q, Markov matrix) by model-identification accuracy on the TRK-03 tune seeds.

Objective (fixed before the run): mean over the TRK-02 windows (CV 1-4 s, CTRV 5-8 s, CA 9-12 s) of the share of scans where
the correct model is the most probable one, tune seeds 0-99. Constraints: per-segment speed RMSE <= 1.05 x the current
defaults, NIS share >= 0.90. The best cell is scored once on the hold-out seeds 100-199. Writes the cell to configs/tracking/imm.yaml
only with --write."""

import argparse
import dataclasses
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_tracking_experiments as R

from hybrid_av.tracking.imm import ImmConfig

GRID = {
    "q_nest": (0.0, 0.5, 1.0, 2.0),
    "q_v": (0.1, 0.3, 1.0),
    "q_psi": (0.3, 0.9, 2.7),
    "q_jerk": (0.3, 1.0, 3.0),
    "q_psidd": (0.03, 0.09, 0.3),
    "pi_diag": (0.9, 0.95),
}
WIN = ((0, 1.0, 4.0), (2, 5.0, 8.0), (1, 9.0, 12.0))  # (model, from, to)


def cell(args) -> dict:
    cfg, seeds = args
    runs = R.stb_batch(seeds, "imm", cfg)
    t = runs[0]["t"]
    mu = np.stack([r["mu"] for r in runs])  # (S, n, 3)
    acc = [float(np.nanmean(np.argmax(np.nan_to_num(mu[:, (t >= a) & (t < b)]), -1) == j)) for j, a, b in WIN]
    return {
        "cfg": dataclasses.asdict(cfg),
        "acc": acc,
        "ident": float(np.mean(acc)),
        **R.seg_means(runs),
        "nis_share": R.nis_share(runs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    base = ImmConfig()
    cfgs = []
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, vals))
        kw["pi_off"] = round((1 - kw["pi_diag"]) / 2, 6)
        cfgs.append(dataclasses.replace(base, **kw))
    ref = cell((base, list(R.TUNE)))
    cells = R._pmap(cell, [(c, list(R.TUNE)) for c in cfgs], a.jobs)
    ok = [
        c
        for c in cells
        if c["nis_share"] >= R.NIS_SHARE_MIN and all(c[k] <= 1.05 * ref[k] for k in R.SEGMENTS)
    ]
    best = max(ok or cells, key=lambda c: (c["ident"], -np.mean([c[k] for k in R.SEGMENTS])))
    cfg = ImmConfig(**best["cfg"])
    hold = cell((cfg, list(R.HOLD)))
    hold_ref = cell((base, list(R.HOLD)))
    a.out.write_text(
        json.dumps(
            {
                "ref": ref,
                "best": best,
                "hold": hold,
                "hold_ref": hold_ref,
                "n_ok": len(ok),
                "n": len(cells),
                "cells": cells,
            },
            indent=1,
        )
    )
    print(
        "ref",
        ref,
        "\nbest",
        best,
        "\nhold",
        hold,
        "\nhold_ref",
        hold_ref,
        "\nfeasible",
        len(ok),
        "of",
        len(cells),
    )
    if a.write:
        (R.IMM_YAML).write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))


if __name__ == "__main__":
    main()
