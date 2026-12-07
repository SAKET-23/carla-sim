"""Detection AP (P2) and test-split inference (detection-3d.md §4).

eval_detection.py --predict --checkpoint best.pth --data /workspace/datasets/det --split test --out PRED_DIR
eval_detection.py --pred PRED_DIR --labels /workspace/datasets/det --split test [--json OUT.json] [--max-range 30 --max-range 50]
(painted data is a separate root passed as --data; `--extra-channels 9` widens the detector input to match.)

Prediction files are label lines plus a trailing score: `x y z l w h yaw class score`. AP is KITTI-style R40
(eval/detection_ap.py), within --max-range metres (default 50): Car at IoU 0.5, Pedestrian and Cyclist at IoU 0.25.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.eval.detection_ap import average_precision_r40
from hybrid_av.perception.base import Box3D
from hybrid_av.perception.datasets.carla_kitti_writer import _CLASS, _NAME, read_labels
from hybrid_av.types import ObjectClass

IOU = {ObjectClass.CAR: 0.5, ObjectClass.PEDESTRIAN: 0.25, ObjectClass.CYCLIST: 0.25}
CFG = Path(__file__).resolve().parents[1] / "configs" / "perception" / "detection3d.yaml"


def read_predictions(path: Path) -> list[Box3D]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f:
            out.append(Box3D(*map(float, f[:7]), _CLASS[f[7]], float(f[8])))
    return out


def write_predictions(path: Path, boxes: list[Box3D]) -> None:
    path.write_text(
        "".join(
            f"{b.x:.6f} {b.y:.6f} {b.z:.6f} {b.length:.6f} {b.width:.6f} {b.height:.6f} {b.yaw:.6f} "
            f"{_NAME[b.cls]} {b.score:.6f}\n"
            for b in boxes
        )
    )


def evaluate(pred: Path, labels: Path, split: str, max_range: float = 50.0) -> dict[str, float]:
    ids = (labels / "ImageSets" / f"{split}.txt").read_text().split()
    gts = [read_labels(labels / "labels" / f"{i}.txt") for i in ids]
    dets = [read_predictions(pred / f"{i}.txt") for i in ids]
    return {_NAME[c]: average_precision_r40(gts, dets, c, iou, max_range) for c, iou in IOU.items()}


def predict(
    checkpoint: Path, data: Path, split: str, out: Path, score_thresh: float, extra_channels: int = 0
) -> None:
    import torch

    from hybrid_av.perception.detection_torch import build

    cfg = yaml.safe_load(CFG.read_text())
    cfg.update(checkpoint=str(checkpoint), device="cuda" if torch.cuda.is_available() else "cpu")
    cfg["pillars"] = {**cfg["pillars"], "extra_channels": extra_channels}
    det = build(cfg)
    det.cfg = replace(det.cfg, score_thresh=score_thresh)
    out.mkdir(parents=True, exist_ok=True)
    for i in (data / "ImageSets" / f"{split}.txt").read_text().split():
        write_predictions(out / f"{i}.txt", det(np.load(data / "points" / f"{i}.npy")))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--predict", action="store_true", help="run the torch detector instead of scoring")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--data", type=Path, help="--predict: dataset root")
    ap.add_argument("--out", type=Path, help="--predict: directory for prediction files")
    ap.add_argument("--score-thresh", type=float, default=0.1, help="--predict: keep AP's low-score tail")
    ap.add_argument(
        "--extra-channels", type=int, default=0, help="--predict: paint columns of the data (9 painted)"
    )
    ap.add_argument(
        "--max-range", type=float, action="append", help="BEV range limit in m, repeatable (default 50)"
    )
    ap.add_argument("--pred", type=Path, help="prediction directory")
    ap.add_argument("--labels", type=Path, help="dataset root (labels/ and ImageSets/)")
    ap.add_argument("--json", type=Path, help="result file (default PRED/detection_ap.json)")
    a = ap.parse_args(argv)
    if a.predict:
        if not (a.checkpoint and a.data and a.out):
            ap.error("--predict needs --checkpoint, --data and --out")
        predict(a.checkpoint, a.data, a.split, a.out, a.score_thresh, a.extra_channels)
        return
    if not (a.pred and a.labels):
        ap.error("give --pred and --labels (or --predict)")
    ranges = a.max_range or [50.0]
    by_range = {f"{r:g}": evaluate(a.pred, a.labels, a.split, r) for r in ranges}
    res = by_range[f"{max(ranges):g}"]
    out = {"split": a.split, "ap_r40": res, **({"by_range": by_range} if len(ranges) > 1 else {})}
    (a.json or a.pred / "detection_ap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
