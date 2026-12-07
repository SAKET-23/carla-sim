"""Capture bag metadata and checksums, and sequence lookups for infra/runpod/x0/capture.sh (X0 A13).

bag_meta.py BAG --sequence NAME [--storage mcap|db3]   write BAG/bag_meta.json (rig, noise, git hash, sha256 of every file)
bag_meta.py BAG --verify                               exit 1 and name the files whose sha256 changed
bag_meta.py --list                                     print the sequence names
bag_meta.py --sequence NAME --get FIELD                print one field of the sequence (lists one per line, dicts as JSON)
"""

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "configs/capture/sequences.yaml"
RIG_FILES = {"v1": "carla_rig.yaml", "v2": "carla_rig_v2.yaml", "slam_capture": "slam_capture.yaml"}
META = "bag_meta.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(bag_dir: Path) -> dict[str, str]:
    return {
        p.relative_to(bag_dir).as_posix(): _sha256(p)
        for p in sorted(bag_dir.rglob("*"))
        if p.is_file() and p.name != META
    }


def _git(repo, *args) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def write_meta(bag_dir, rig_yaml, args: dict, repo) -> dict:
    """Write bag_dir/bag_meta.json and return it. `args` is merged in as given (world_dt, town, scenario, seed,
    weather, bg_vehicles, bg_walkers, sequence, ...)."""
    bag_dir, rig_yaml = Path(bag_dir), Path(rig_yaml)
    meta = {
        "git_hash": _git(repo, "rev-parse", "HEAD"),
        "dirty": bool(_git(repo, "status", "--porcelain")),
        "rig": {
            "file": rig_yaml.name,
            "sha256": _sha256(rig_yaml),
            "noise": yaml.safe_load(rig_yaml.read_text()).get("noise"),
        },
        **args,
        "utc_time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": _files(bag_dir),
    }
    (bag_dir / META).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def verify_meta(bag_dir) -> list[str]:
    """Files whose sha256 differs from bag_meta.json, or that are missing (files added later are not checked)."""
    bag_dir = Path(bag_dir)
    recorded = json.loads((bag_dir / META).read_text())["files"]
    return sorted(
        name
        for name, digest in recorded.items()
        if not (bag_dir / name).is_file() or _sha256(bag_dir / name) != digest
    )


def sequence(name: str, path: Path = SEQUENCES) -> dict:
    by_name = {s["name"]: s for s in yaml.safe_load(path.read_text())["sequences"]}
    if name not in by_name:
        raise SystemExit(f"unknown sequence {name!r}; known: {', '.join(sorted(by_name))}")
    return by_name[name]


def _field(seq: dict, field: str):
    """Shell view of a sequence field; the bg counts are flattened to bg_vehicles / bg_walkers."""
    values = {**seq, "bg_vehicles": seq["bg"]["vehicles"], "bg_walkers": seq["bg"]["walkers"]}
    return values[field]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", nargs="?", type=Path)
    ap.add_argument("--sequence")
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--get")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--storage", default="mcap", help="rosbag2 storage id the bag was recorded with")
    ap.add_argument("--repo", type=Path, default=ROOT)
    a = ap.parse_args(argv)

    if a.list:
        print("\n".join(s["name"] for s in yaml.safe_load(a.sequences.read_text())["sequences"]))
        return 0
    if a.get:
        v = _field(sequence(a.sequence, a.sequences), a.get)
        print(
            "\n".join(map(str, v))
            if isinstance(v, list)
            else json.dumps(v)
            if isinstance(v, (dict, type(None)))
            else v
        )
        return 0
    if a.bag is None:
        ap.error("BAG is required")
    if a.verify:
        bad = verify_meta(a.bag)
        print("\n".join(bad) if bad else "ok")
        return 1 if bad else 0
    seq = sequence(a.sequence, a.sequences)
    keep = ("world_dt", "town", "scenario", "seed", "weather")
    args = {k: seq[k] for k in keep} | {
        "bg_vehicles": seq["bg"]["vehicles"],
        "bg_walkers": seq["bg"]["walkers"],
        "sequence": seq["name"],
        "storage": a.storage,
    }
    write_meta(a.bag, ROOT / "configs/sensors" / RIG_FILES[seq["rig"]], args, a.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
