"""Seed isolation check: no run directory may have used a held-out seed (Plan X1 risk X-17)."""

import csv
import json
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

HELDOUT_MIN = 100_000
LEDGER = Path("results/heldout_ledger.jsonl")
FREEZE = Path("results/FREEZE.json")


class HeldoutSeedError(ValueError):
    """A held-out seed was requested without `heldout_ok`."""


def is_heldout(seeds: Iterable[int]) -> bool:
    return any(s >= HELDOUT_MIN for s in seeds)


def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def record_use(entry: dict, ledger_path: Path = LEDGER) -> None:
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def guard_seeds(
    seeds: Iterable[int],
    *,
    heldout_ok: bool,
    final: bool = False,
    freeze_path: Path = FREEZE,
    ledger_path: Path = LEDGER,
    purpose: str = "",
    config_sha256: str = "",
) -> None:
    """Raise HeldoutSeedError on a held-out seed unless `heldout_ok`; `final` also needs a freeze record matching the
    exact git tag and no earlier final use under another tag. Every allowed held-out use appends a ledger line."""
    seeds = list(seeds)
    if not is_heldout(seeds):
        return
    if not heldout_ok:
        raise HeldoutSeedError(f"seeds >= {HELDOUT_MIN} are held out (max {max(seeds)}); needs heldout_ok")
    tag = _git("describe", "--exact-match", "--tags")
    if final:
        try:
            frozen = json.loads(Path(freeze_path).read_text()).get("tag")
        except (OSError, ValueError):
            raise HeldoutSeedError(f"final run needs a readable freeze record at {freeze_path}") from None
        if not tag or frozen != tag:
            raise HeldoutSeedError(f"freeze tag {frozen!r} is not the checked-out tag {tag!r}")
        if Path(ledger_path).exists():
            for line in Path(ledger_path).read_text().splitlines():
                row = json.loads(line)
                if row.get("final") and row.get("tag") != tag:
                    raise HeldoutSeedError(f"held-out seeds already used for final under {row.get('tag')!r}")
    record_use(
        {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": purpose,
            "seed_min": min(seeds),
            "seed_max": max(seeds),
            "config_sha256": config_sha256,
            "git_sha": _git("rev-parse", "HEAD"),
            "tag": tag,
            "final": final,
        },
        ledger_path,
    )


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
