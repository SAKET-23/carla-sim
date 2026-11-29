"""Merge per-town dataset parts (ids restart at 0 in each) into one dataset with a global id sequence.

merge_dataset_parts.py --kind det --parts DIR [DIR ...] --out DIR [--link] [--force]
"""

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

HELD_OUT = "Town10HD"
SPLITS = ("train", "val", "test")
LAYOUT = {  # kind -> (per-frame file templates, split-file template)
    "det": (("points/{}.npy", "labels/{}.txt"), "ImageSets/{}.txt"),
    "seg": (("images/{}.png", "labels/{}.png"), "{}.txt"),
}


def put(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # cross-device or unsupported: copy
    shutil.copyfile(src, dst)


def part_frames(part: Path, split_tmpl: str) -> list[tuple[str, str, str]]:
    """(old id, town, split) per frame of one part; fails on an id in two splits."""
    towns = {f"{int(r['idx']):06d}": r["town"] for r in csv.DictReader((part / "meta.csv").open())}
    seen: dict[str, str] = {}
    for split in SPLITS:
        f = part / split_tmpl.format(split)
        for i in f.read_text().split() if f.exists() else []:
            if i in seen:
                sys.exit(f"error: {part}: id {i} is in two splits ({seen[i]}, {split})")
            seen[i] = split
    return [(i, towns[i], s) for i, s in seen.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", required=True, choices=list(LAYOUT))
    ap.add_argument("--parts", required=True, nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--link", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    files, split_tmpl = LAYOUT[a.kind]

    plan = []  # (part, old id, town, split), checked fully before anything is written
    for p in a.parts:
        for i, town, split in part_frames(p, split_tmpl):
            if town.startswith(HELD_OUT) and split != "test":
                sys.exit(f"error: {p}: frame {i} from held-out {town} is in {split}")
            plan.append((p, i, town, split))
    if a.out.exists() and any(a.out.iterdir()):
        if not a.force:
            sys.exit(f"error: {a.out} is not empty (use --force)")
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True, exist_ok=True)

    ids: dict[str, list[str]] = {s: [] for s in SPLITS}
    meta = ["idx,town,split"]
    labels = {s: Counter() for s in SPLITS}
    for n, (p, old, town, split) in enumerate(plan):
        new = f"{n:06d}"
        for t in files:
            put(p / t.format(old), a.out / t.format(new), a.link)
        ids[split].append(new)
        meta.append(f"{n},{town},{split}")
        if a.kind == "det":
            labels[split].update(
                ln.split()[7] for ln in (p / f"labels/{old}.txt").read_text().splitlines() if ln.strip()
            )
    for s, v in ids.items():
        if v:
            f = a.out / split_tmpl.format(s)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(f"{i}\n" for i in v))
    (a.out / "meta.csv").write_text("\n".join(meta) + "\n")
    if a.kind == "seg":
        for s in SPLITS:
            tot: Counter = Counter()
            for p in a.parts:
                h = p / f"hist_{s}.json"
                if h.exists():
                    tot.update(json.loads(h.read_text()))
            if tot:
                (a.out / f"hist_{s}.json").write_text(json.dumps(dict(tot), sort_keys=True))
    for s in SPLITS:
        extra = f"  classes {dict(labels[s])}" if a.kind == "det" else ""
        print(f"{s}: {len(ids[s])} frames{extra}")


if __name__ == "__main__":
    main()
