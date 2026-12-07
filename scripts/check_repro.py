"""Reproduction checks for the published numbers (Plan X8 Task A7): pins, hygiene, tables.

  uv run python scripts/check_repro.py {pins|hygiene|tables|all}
Prints one line per failed check (and `warn:` lines that do not fail); exit 0 when nothing failed.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILES = ("infra/runpod/Dockerfile", "infra/dev/Dockerfile.ros-dev")
SECRETS = (
    r"sk-ant-",
    r"ghp_",
    r"AKIA",
    r"-----BEGIN .*PRIVATE KEY",
    r"(api[_-]?key|token|secret)\s*[:=]\s*['\"][A-Za-z0-9_\-]{20,}['\"]",
)
SELF = ("scripts/check_repro.py", "tests/infra/test_check_repro.py")  # they hold the patterns as text
TRAILER = re.compile(r"^(Co-Authored-By|Signed-off-by):", re.IGNORECASE | re.MULTILINE)
MAX_BYTES = 50 * 1024 * 1024


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    return r.stdout if r.returncode == 0 else ""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pins(root: Path = ROOT) -> list[str]:
    lock = json.loads((root / "infra/pins.lock.json").read_text())
    by_ref = {v["ref"]: v["digest"] for v in lock["images"].values()}
    bad = []
    for df in DOCKERFILES:
        stages: set[str] = set()
        for line in (root / df).read_text().splitlines():
            m = re.match(r"FROM\s+(\S+)(?:\s+AS\s+(\S+))?", line, re.IGNORECASE)
            if not m:
                continue
            image, alias = m.groups()
            if alias:
                stages.add(alias)
            if image in stages:
                continue
            ref, _, digest = image.partition("@")
            if not digest and not by_ref.get(ref):  # lock digest not yet filled in on the pod
                print(f"warn: {df}: FROM {image} digest pending (A7 step 6, pod)")
            elif not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                bad.append(f"{df}: FROM {image} has no @sha256 digest")
            elif by_ref.get(ref) != digest:
                bad.append(f"{df}: digest of {ref} differs from infra/pins.lock.json ({by_ref.get(ref)})")
    uv = root / "uv.lock"
    if not uv.is_file() or _sha(uv) != lock["uv_lock_sha256"]:
        bad.append("uv.lock missing or its sha256 differs from uv_lock_sha256")
    py = (root / "pyproject.toml").read_text()
    bad += [f"pyproject.toml no longer pins {p}" for p in ("carla==0.9.16", "torch==2.14.1") if p not in py]
    sums = list(Path(os.environ.get("CARLA_DL", "/workspace/carla/downloads")).glob("*.sha256"))
    want = lock["carla_server"]["sha256"]
    if sums and any(s.read_text().strip() != want for s in sums):  # install_carla.sh verify_sha records these
        bad.append("carla server tarball sha256 differs from infra/pins.lock.json")
    for name, w in lock["wheels"].items():
        if not w.get("sha256"):
            print(f"warn: wheel {name} hash pending (X8 B1)")
    return bad


def _tracked(root: Path) -> list[str]:
    return [f for f in _git(root, "ls-files").splitlines() if (root / f).is_file()]


def hygiene(root: Path = ROOT, tag: str | None = None) -> list[str]:
    files, bad = _tracked(root), []
    bad += [f"{f}: tracked path under Plan/ or docs/" for f in files if f.startswith(("Plan/", "docs/"))]
    rx = re.compile("|".join(SECRETS), re.IGNORECASE)
    for f in files:
        p = root / f
        if f in SELF or p.stat().st_size > MAX_BYTES:
            continue
        try:
            text = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        bad += [f"{f}:{i}: secret pattern" for i, ln in enumerate(text.splitlines(), 1) if rx.search(ln)]
    bad += [
        f"{f}: over 50 MB"
        for f in files
        if f.startswith("results/") and (root / f).stat().st_size > MAX_BYTES
    ]
    if tag is None:
        try:
            tag = json.loads((root / "results/FREEZE.json").read_text())["tag"]
        except (OSError, KeyError, ValueError):
            tag = None
    after = set(_git(root, "rev-list", f"{tag}..HEAD").split()) if tag else set()
    for sha in _git(root, "rev-list", "HEAD").split():
        if TRAILER.search(_git(root, "show", "-s", "--format=%B", sha)):
            if sha in after:
                bad.append(f"{sha[:10]}: Co-Authored-By/Signed-off-by trailer after the freeze tag")
            else:
                print(f"warn: {sha[:10]}: trailer in a commit before the freeze tag")
    return bad


def tables(root: Path = ROOT) -> list[str]:
    from hybrid_av.eval.final_bench import DEFAULT_MATRIX, load_matrix
    from hybrid_av.eval.final_report import write_report

    final = root / "results/final"
    runs = {b: final / b for b in ("litesim", "carla") if (final / b / "episodes").is_dir()}
    if not runs:
        return ["results/final has no episodes"]
    with tempfile.TemporaryDirectory() as td:
        write_report(
            runs, Path(td), load_matrix(DEFAULT_MATRIX), ROOT / "configs/eval/targets.yaml", root / "results"
        )
        return [
            f"results/final/report/{f} differs from the regenerated one"
            for f in ("report.md", "cells.csv", "pairs.csv")
            if not (final / "report" / f).is_file()
            or (final / "report" / f).read_bytes() != (Path(td) / f).read_bytes()
        ]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("check", choices=("pins", "hygiene", "tables", "all"))
    a = ap.parse_args(argv)
    bad = []
    for name in ("pins", "hygiene", "tables") if a.check == "all" else (a.check,):
        bad += [f"{name}: {m}" for m in globals()[name]()]
    print("\n".join(bad) or "repro checks ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
