"""Run a benchmark YAML (methods x scenarios x seeds) and write rows.csv, summary.json and report.md to a run directory."""

import argparse
import os
import sys
from pathlib import Path

import yaml

from hybrid_av.config import make_run_dir
from hybrid_av.eval.benchmark import run_benchmark
from hybrid_av.eval.seeds import check_seed_isolation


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
    a = ap.parse_args()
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
    )
    print((d / "report.md").read_text())
    print(f"{len(rep.rows)} episodes -> {d}")


if __name__ == "__main__":
    main()
