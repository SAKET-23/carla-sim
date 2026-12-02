"""Seed isolation check: no run directory may have used a held-out seed (Plan X1 risk X-17)."""

import csv
import json
from pathlib import Path


def _json_seeds(obj) -> list[int]:
    """Every seed under a `seeds` list or a `seed_range` [lo, hi) anywhere in a JSON document."""
    out: list[int] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "seeds" and isinstance(v, list):
                out += [int(s) for s in v if isinstance(s, (int, float))]
            elif k == "seed_range" and isinstance(v, list) and len(v) == 2:
                out.append(int(v[1]) - 1)
            else:
                out += _json_seeds(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _json_seeds(v)
    return out


def check_seed_isolation(
    run_dirs: list[Path], limit: int = 100_000, allow: tuple[str, ...] = ()
) -> list[str]:
    """One message per seed >= `limit` found in rows.csv, JSON summaries or configs; dirs named in `allow` are skipped."""
    bad: list[str] = []
    for d in map(Path, run_dirs):
        if d.name in allow:
            continue
        found: dict[Path, set[int]] = {}
        for p in sorted(d.rglob("rows.csv")):
            with open(p, newline="") as f:
                found[p] = {int(float(r["seed"])) for r in csv.DictReader(f) if r.get("seed")}
        for p in sorted(d.rglob("*.json")):
            try:
                found.setdefault(p, set()).update(_json_seeds(json.loads(p.read_text())))
            except ValueError:
                continue  # not JSON we can read; nothing to check
        bad += [f"{p}: seed {s} >= {limit}" for p, ss in found.items() for s in sorted(ss) if s >= limit]
    return bad
