"""Per-class operating score thresholds for the PointPillars detector, picked on a validation split (never on evidence packs).

  select_det_thresholds.py --data DIR --checkpoint model.pth --out configs/perception/det_thresholds.yaml [--device]
DIR is our KITTI-like dataset (points/*.npy, labels/*.txt, ImageSets/val.txt). Per class the threshold maximises F1 over
0.30..0.99 (never below 0.3). Matching is eval_detection's: 3D IoU, greedy by score, within 50 m, Car 0.5 /
Pedestrian 0.25 / Cyclist 0.25. A class with fewer than MIN_GT val boxes takes the threshold of the class with the most
val data (if that one has >= MIN_GT, else 0.3); the yaml says which rule was used.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from eval_detection import IOU

from hybrid_av.geometry import iou_3d
from hybrid_av.perception.base import Box3D
from hybrid_av.perception.datasets.carla_kitti_writer import _NAME, read_labels

MIN_GT, FLOOR, RANGE_M = 20, 0.3, 50.0
GRID = np.round(np.arange(FLOOR, 1.0, 0.01), 2)


def _tp_flags(gts, dets, cls, iou_thresh):
    """(scores, is_tp, n_gt) over all frames; greedy by score, so a threshold only drops a suffix of the matches."""
    keep = lambda bs: [b for b in bs if b.cls == cls and np.hypot(b.x, b.y) <= RANGE_M]
    scores, tp, n_gt = [], [], 0
    for g, d in zip(gts, dets, strict=True):
        g, used = keep(g), set()
        n_gt += len(g)
        for b in sorted(keep(d), key=lambda b: -b.score):
            ious = [-1.0 if k in used else iou_3d(b, x) for k, x in enumerate(g)]
            k = int(np.argmax(ious)) if ious else -1
            hit = k >= 0 and ious[k] >= iou_thresh
            used |= {k} if hit else set()
            scores.append(b.score), tp.append(hit)
    return np.array(scores), np.array(tp, bool), n_gt


def _prf(scores, tp, n_gt, t):
    m = scores >= t
    ntp, nd = int((tp & m).sum()), int(m.sum())
    p, r = (ntp / nd if nd else 0.0), (ntp / n_gt if n_gt else 0.0)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def select(gts: list[list[Box3D]], dets: list[list[Box3D]]) -> dict:
    per = {}
    for cls, iou in IOU.items():
        s, tp, n = _tp_flags(gts, dets, cls, iou)
        best = max(GRID, key=lambda t: (_prf(s, tp, n, t)["f1"], -t))  # ties: lower threshold
        per[_NAME[cls]] = {
            "n_gt": n,
            "iou": iou,
            "threshold": float(best),
            "source": "val max-F1",
            **_prf(s, tp, n, best),
        }
    rich = max(per, key=lambda c: per[c]["n_gt"])
    ok = per[rich]["n_gt"] >= MIN_GT
    fb, src = (per[rich]["threshold"], f"{rich} val max-F1") if ok else (FLOOR, f"floor {FLOOR}")
    for v in per.values():
        if v["n_gt"] < MIN_GT:
            v["threshold"], v["source"] = float(fb), f"fallback: <{MIN_GT} val GT, using {src}"
    return {"thresholds": {c: v["threshold"] for c, v in per.items()}, "classes": per}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    from dataclasses import replace

    from hybrid_av.perception.detection_torch import build

    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/perception/detection3d.yaml").read_text()
    )
    det = build({**cfg, "checkpoint": str(a.checkpoint), "device": a.device})
    det.cfg = replace(det.cfg, score_thresh=FLOOR)
    ids = (a.data / "ImageSets" / "val.txt").read_text().split()
    gts = [read_labels(a.data / "labels" / f"{i}.txt") for i in ids]
    dets = [det(np.load(a.data / "points" / f"{i}.npy").astype(np.float32)) for i in ids]
    res = select(gts, dets)
    res["val"] = {
        "path": str(a.data),
        "frames": len(ids),
        "range_m": RANGE_M,
        "checkpoint": str(a.checkpoint),
    }
    a.out.write_text(yaml.safe_dump(res, sort_keys=False))
    print(yaml.safe_dump(res["thresholds"]))


if __name__ == "__main__":
    main()
