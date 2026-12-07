"""Run a benchmark YAML (methods x scenarios x seeds) and write rows.csv, summary.json and report.md to a run directory."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from hybrid_av.config import make_run_dir
from hybrid_av.eval.benchmark import run_benchmark
from hybrid_av.eval.seeds import check_seed_isolation

HELDOUT_PURPOSE = "x1 litesim legacy stack"


def _heldout_preflight(out: Path, ledger: Path = Path("results/heldout_ledger.jsonl")) -> None:
    """Exit 1 unless the tree is clean, HEAD has a bench-litesim-* tag, `out` is absent and the ledger has no such use yet."""

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=False).stdout.strip()

    used = ledger.exists() and any(
        json.loads(x).get("purpose") == HELDOUT_PURPOSE for x in ledger.read_text().splitlines() if x
    )
    why = (
        "git tree is not clean"
        if git("status", "--porcelain")
        else "HEAD has no bench-litesim-* tag"
        if not git("tag", "--points-at", "HEAD", "--list", "bench-litesim-*")
        else f"{out} already exists"
        if out.exists()
        else "the ledger already holds this held-out run"
        if used
        else ""
    )
    if why:
        print(f"held-out run refused: {why}", file=sys.stderr)
        raise SystemExit(1)


def main() -> None:
    if "--check-seeds" in sys.argv:  # eval_policy.py --check-seeds DIR...
        dirs = [Path(d) for d in sys.argv[sys.argv.index("--check-seeds") + 1 :]]
        bad = check_seed_isolation(dirs)
        print("\n".join(bad) or "seed isolation ok")
        raise SystemExit(1 if bad else 0)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--policy", type=Path, default=None, help="overrides the path of every `policy` method")
    ap.add_argument("--servers", default=None, help="CARLA RPC ports, e.g. 2000,3000 (carla benchmarks)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument(
        "--heldout", action="store_true", help="the one-time held-out run, results go to --out itself"
    )
    a = ap.parse_args()
    if a.heldout:
        _heldout_preflight(a.out)
        a.out.mkdir(parents=True)
        d = a.out
        (d / "config.json").write_text(json.dumps({"bench": yaml.safe_load(a.bench.read_text())}, indent=2))
    else:
        d = make_run_dir(
            "eval_policy",
            {
                "bench": yaml.safe_load(a.bench.read_text()),
                "args": {"policy": a.policy, "workers": a.workers, "servers": a.servers},
            },
            root=a.out,
        )
    rep = run_benchmark(
        a.bench,
        d,
        workers=a.workers,
        policy_path=a.policy,
        servers=[int(p) for p in a.servers.split(",")] if a.servers else None,
        heldout_ok=a.heldout,
        purpose=HELDOUT_PURPOSE if a.heldout else "",
    )
    print((d / "report.md").read_text())
    print(f"{len(rep.rows)} episodes -> {d}")


if __name__ == "__main__":
    main()
