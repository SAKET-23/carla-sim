"""Offline pass over a CARLA evidence pack: PointPillars on every recorded LiDAR scan (L2 layout detections, TP/FP/FN).

  evidence_det.py --pack DIR --checkpoint model.pth [--device cpu|mps] [--thresholds YAML] [--score 0.3]
Per-class score thresholds come from --thresholds (default configs/perception/det_thresholds.yaml, written by
select_det_thresholds.py on a validation set) else --score for every class; they are stored in metrics.json
("det_thresholds"). Detections below their class threshold are neither drawn nor counted.
Scans are (N,4) base_link x y z intensity, the frame the detector was trained on (gen_detection_dataset.lidar_in_base).
Writes outputs/det_NNNN.npz ("detections@tick" = (D,9) x y z l w h yaw score cls, cls = CLASSES index) and updates
manifest.json, metrics_per_tick.csv (tp/fp/fn, overall and per class) and metrics.json (tp/fp/fn, ap_r40_<class>).
GT boxes with fewer LiDAR points than their class MIN_POINTS (hybrid_av.perception.visibility, the dataset label
rule) are DontCare: not FN, and a detection matched to one is neither TP nor FP nor in AP. Per tick gt_visible and
gt_hidden are recorded (CSV), their sums in metrics.json.
Matching is greedy by score on BEV IoU >= 0.5 (Car) / 0.25 (Pedestrian, Cyclist), within 50 m. Trucks are GT Cars
(the detector trains them as Car).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.eval.detection_ap import average_precision_r40
from hybrid_av.geometry import iou_bev
from hybrid_av.perception.base import Box3D
from hybrid_av.perception.visibility import actors_visible
from hybrid_av.types import ObjectClass as OC
from hybrid_av.viz.evidence.metrics import CLASSES
from hybrid_av.viz.evidence.pack import SHARD, Pack
from hybrid_av.viz.evidence.tickmetrics import summarize

RANGE_M = 50.0
_CFG = Path(__file__).resolve().parents[1] / "configs/perception/detection3d.yaml"
_OC = (OC.CAR, OC.CAR, OC.CYCLIST, OC.PEDESTRIAN)  # CLASSES index -> detector class
_IDX = {OC.CAR: 0, OC.CYCLIST: 2, OC.PEDESTRIAN: 3}  # detector class -> CLASSES index
_THR_FILE = Path(__file__).resolve().parents[1] / "configs/perception/det_thresholds.yaml"
_THR = {OC.CAR: 0.5, OC.CYCLIST: 0.25, OC.PEDESTRIAN: 0.25}


def _flat(b: Box3D) -> Box3D:
    """BEV only: ego-frame z differs between detections (ego-relative) and recorded actors."""
    return Box3D(b.x, b.y, 0.0, b.length, b.width, 1.0, b.yaw, b.cls, b.score)


def _gt_boxes(actors: np.ndarray) -> list[Box3D]:
    return [_flat(Box3D(*a[2:9], _OC[int(a[1])], 1.0)) for a in actors]


def _counts(gt: list[Box3D], dets: list[Box3D], hidden: list[bool] | None = None) -> tuple[dict, list[Box3D]]:
    """Counts and the detections that are not DontCare (matched to a hidden GT box)."""
    hidden = hidden or [False] * len(gt)
    kept = []
    out = {f"{k}_{c}": 0 for k in ("tp", "fp", "fn") for c in CLASSES}
    free = [True] * len(gt)
    for d in sorted(dets, key=lambda b: -b.score):
        ious = [iou_bev(d, g) if free[i] and g.cls == d.cls else 0.0 for i, g in enumerate(gt)]
        i = int(np.argmax(ious)) if ious else -1
        hit = i >= 0 and ious[i] >= _THR[d.cls]
        if hit:
            free[i] = False
            if hidden[i]:
                continue
        kept.append(d)
        out[("tp" if hit else "fp") + "_" + CLASSES[_IDX[d.cls]]] += 1
    for g, f, h in zip(gt, free, hidden, strict=True):
        out["fn_" + CLASSES[_IDX[g.cls]]] += f and not h
    for k in ("tp", "fp", "fn"):
        out[k] = sum(out[f"{k}_{c}"] for c in CLASSES)
    return out, kept


def run(pack_dir: Path, detector, score: float = 0.3, thresholds: dict | None = None) -> dict:
    """`detector(points) -> list[Box3D]` (TorchDetector). `thresholds`: {class name: score}, else `score` for all."""
    thr = {c: float((thresholds or {}).get(c, score)) for c in ("Car", "Cyclist", "Pedestrian")}
    pack = Pack(pack_dir)
    cols, shards, all_gt, all_det, t0 = {}, {}, [], [], time.time()
    for tick in pack.ticks():
        pts, actors = pack.get("lidar", tick), pack.get("actors", tick)
        if pts is None or actors is None:
            continue
        dets = [
            d
            for d in detector(pts.astype(np.float32))
            if d.score >= thr[CLASSES[_IDX[d.cls]]] and np.hypot(d.x, d.y) <= RANGE_M
        ]
        near = actors[np.hypot(actors[:, 2], actors[:, 3]) <= RANGE_M]
        gt, vis = _gt_boxes(near), actors_visible(pts, near)
        cols[tick], kept = _counts(gt, [_flat(d) for d in dets], list(~vis))
        cols[tick].update(gt_visible=int(vis.sum()), gt_hidden=int((~vis).sum()))
        all_gt.append([g for g, v in zip(gt, vis, strict=True) if v]), all_det.append(kept)
        shards.setdefault(tick // SHARD, {})[f"detections@{tick}"] = np.array(
            [[d.x, d.y, d.z, d.length, d.width, d.height, d.yaw, d.score, _IDX[d.cls]] for d in dets], float
        ).reshape(-1, 9)
    (pack_dir / "outputs").mkdir(exist_ok=True)
    for k, arrays in shards.items():
        np.savez_compressed(pack_dir / "outputs" / f"det_{k:04d}.npz", **arrays)
    ap = {
        f"ap_r40_{CLASSES[i]}": average_precision_r40(all_gt, all_det, c, _THR[c], RANGE_M)
        for c, i in _IDX.items()
        if any(b.cls == c for g in all_gt for b in g)
    }
    _update(pack_dir, cols, ap, thr)
    print(f"{(time.time() - t0) / max(len(cols), 1):.2f} s per tick over {len(cols)} ticks")
    return cols


def _update(pack_dir: Path, cols: dict, ap: dict, thr: dict) -> None:
    f = pack_dir / "metrics_per_tick.csv"
    rows = list(csv.DictReader(f.open()))
    names = list(rows[0]) + [
        c for c in dict.fromkeys(k for r in cols.values() for k in r) if c not in rows[0]
    ]
    for r in rows:
        r.update(cols.get(int(r["tick"]), {}))
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, names, restval="")
        w.writeheader()
        w.writerows(rows)
    m = json.loads((pack_dir / "manifest.json").read_text())
    m["streams"] = sorted({*m["streams"], "detections"})
    m["missing"] = [s for s in m["missing"] if s != "detections"]
    (pack_dir / "manifest.json").write_text(json.dumps(m, indent=2))
    pack = Pack(pack_dir)
    mj = json.loads((pack_dir / "metrics.json").read_text())
    new = summarize(
        lambda c: pack._cols.get(c, np.full(len(pack.frames), np.nan)), len(pack.frames), m["bars"]
    )
    mj["summary"].update({k: new[k] for k in ("tp", "fp", "fn")}, **ap)
    mj["summary"].update({k: sum(r[k] for r in cols.values()) for k in ("gt_visible", "gt_hidden")})
    mj["det_thresholds"] = thr
    (pack_dir / "metrics.json").write_text(json.dumps(mj, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    ap.add_argument("--score", type=float, default=0.3, help="threshold for every class without --thresholds")
    ap.add_argument("--thresholds", type=Path, default=_THR_FILE if _THR_FILE.exists() else None)
    a = ap.parse_args(argv)
    from hybrid_av.perception.detection_torch import build

    cfg = yaml.safe_load(_CFG.read_text())
    thr = yaml.safe_load(a.thresholds.read_text())["thresholds"] if a.thresholds else None
    cfg["pillars"]["score_thresh"] = min(cfg["pillars"]["score_thresh"], a.score, *(thr or {}).values())
    run(a.pack, build({**cfg, "checkpoint": str(a.checkpoint), "device": a.device}), a.score, thr)


if __name__ == "__main__":
    main()
