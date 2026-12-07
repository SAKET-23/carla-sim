"""Painted-vs-unpainted detection AP table (X5 A12): one row per class and range, one column per variant and split.

eval_painting.py --runs unpainted=DIR,scores=DIR[,onehot=DIR,oracle=DIR] --labels DATASET --splits val,test --out table.md
Each run DIR holds one prediction directory per split (DIR/<split>/<id>.txt, as eval_detection.py --predict writes).
Car is scored at IoU 0.5 and 0.7, Pedestrian and Cyclist at 0.25, within 30 m and within 50 m (BEV).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detection import read_predictions

from hybrid_av.eval.detection_ap import average_precision_r40
from hybrid_av.perception.datasets.carla_kitti_writer import read_labels
from hybrid_av.types import ObjectClass

ROWS = [
    ("Car@0.5", ObjectClass.CAR, 0.5),
    ("Car@0.7", ObjectClass.CAR, 0.7),
    ("Pedestrian@0.25", ObjectClass.PEDESTRIAN, 0.25),
    ("Cyclist@0.25", ObjectClass.CYCLIST, 0.25),
]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="name=DIR,... (unpainted first)")
    ap.add_argument("--labels", type=Path, required=True, help="dataset root with labels/ and ImageSets/")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--ranges", default="30,50", help="BEV range limits, m")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    runs = [kv.split("=", 1) for kv in a.runs.split(",")]
    splits, ranges = a.splits.split(","), [float(r) for r in a.ranges.split(",")]
    for name, d in runs:
        for split in splits:
            if not (Path(d) / split).is_dir():
                sys.exit(f"variant {name!r}: no prediction directory {Path(d) / split}")
    gts = {}
    for split in splits:
        ids = (a.labels / "ImageSets" / f"{split}.txt").read_text().split()
        gts[split] = (ids, [read_labels(a.labels / "labels" / f"{i}.txt") for i in ids])
    cols = [f"{name} {split}" for name, _ in runs for split in splits]
    lines = ["| " + " | ".join(["class", "range", *cols]) + " |", "|" + "---|" * (2 + len(cols))]
    for label, cls, iou in ROWS:
        for r in ranges:
            cells = []
            for _, d in runs:
                for split in splits:
                    ids, g = gts[split]
                    dets = [read_predictions(Path(d) / split / f"{i}.txt") for i in ids]
                    cells.append(f"{average_precision_r40(g, dets, cls, iou, r):.3f}")
            lines.append("| " + " | ".join([label, f"<={r:g} m", *cells]) + " |")
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
