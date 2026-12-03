"""Seed isolation check: no run directory may have used a held-out seed (Plan X1 risk X-17)."""

import csv
import json
from pathlib import Path


def _json_seeds(obj) -> list[int]:
    """Seeds in any JSON run file: `seed` ints, `seeds` lists, and inclusive `*_seeds: [lo, hi]` ranges."""
    out: list[int] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ints = isinstance(v, list) and all(isinstance(s, int) for s in v)
            if k == "seed" and isinstance(v, int):
                out.append(v)
            elif k == "seeds" and ints:
                out += v
            elif k.endswith("_seeds") and ints and len(v) == 2:
                out.append(max(v))
            else:
                out += _json_seeds(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _json_seeds(v)
    elif isinstance(obj, str) and obj[:1] in "[{":  # edit-loop tool results are JSON strings inside JSON
        try:
            out += _json_seeds(json.loads(obj))
        except ValueError:
            pass
    return out


def check_seed_isolation(
    run_dirs: list[Path], limit: int = 100_000, allow: tuple[str, ...] = ()
) -> list[str]:
    """One message per seed >= `limit` found in rows.csv, JSON/JSONL summaries or configs; dirs named in `allow` are skipped."""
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
        for p in sorted(d.rglob("*.jsonl")):
            for line in p.read_text().splitlines():
                try:
                    found.setdefault(p, set()).update(_json_seeds(json.loads(line)))
                except ValueError:
                    continue  # not a JSON line
        bad += [f"{p}: seed {s} >= {limit}" for p, ss in found.items() for s in sorted(ss) if s >= limit]
    return bad
