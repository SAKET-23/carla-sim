"""Offline pass over a CARLA evidence pack: segment the 6 surround cameras and fuse a BEV (L3 layout).

  evidence_seg.py --pack DIR --model seg.pth [--device cpu|mps] [--bev-cells 200]
Writes outputs/seg/<cam>/<tick>.png (PIDNet train-class ids), outputs/bev_NNNN.npz ("costmap" = BEV of the prediction,
"bev_gt" = the same for the semantic GT cameras raw/cam/sem_<F..RR>), and updates manifest.json,
metrics_per_tick.csv (seg_miou_<cam>, iou_<class>) and metrics.json. BEV ids (GT boxes with too few LiDAR points are left out, as in evidence_det.py): 1..4 = CLASSES (Car, Truck, Cyclist,
Pedestrian) from rotated 3D boxes (costmap: outputs/det_*.npz, run evidence_det.py first; bev_gt: GT actors), never from
IPM, which smears anything above the ground; 5 road, 6 sidewalk from flat-ground IPM of the segmentation.
Ego body: pixels that the GT labels vehicle in >= 95% of the frames (static in the camera) are saved as
outputs/ego_mask_<cam>.png and excluded from seg mIoU, IPM and the confusion matrices (outputs/seg_confusion.json,
rows GT, cols prediction, TRAIN_CLASSES order); the ego footprint is cleared from the BEV.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.perception.classes import CARLA_TAG_TO_TRAIN, IGNORE_ID, TRAIN_CLASSES
from hybrid_av.perception.visibility import actors_visible
from hybrid_av.viz.evidence.ipm import bev_from_cameras, boxes_bev, clear_ego
from hybrid_av.viz.evidence.metrics import CLASSES, SURROUND_CAMS, seg_iou
from hybrid_av.viz.evidence.pack import _NSEG, _SUB, BEV_NAMES, SHARD, Pack, _save_image
from hybrid_av.viz.evidence.tickmetrics import summarize

GROUND_ID = np.zeros(256, np.uint8)  # train class -> BEV ground id
GROUND_ID[TRAIN_CLASSES.index("road")], GROUND_ID[TRAIN_CLASSES.index("sidewalk")] = 5, 6
EGO_FRAC = 0.95
_SEG_CFG = Path(__file__).resolve().parents[1] / "configs/perception/segmentation.yaml"


def _rig(pack_dir: Path):
    mounts, fov = {}, 90.0
    for s in yaml.safe_load((pack_dir / "rig.yaml").read_text())["sensors"]:
        if s["id"] in SURROUND_CAMS:
            m = s["mount"]
            mounts[s["id"]], fov = (m["x"], m["y"], m["z"], m["yaw"]), float(s["attributes"]["fov"])
    return mounts, fov


def _boxes(a: np.ndarray, cols: list) -> np.ndarray:
    """Rows x y l w yaw id for boxes_bev; `cols` picks x y l w yaw cls, the BEV id is cls + 1."""
    b = a[:, cols].astype(float)
    b[:, 5] += 1
    return b


def _paint(ground: np.ndarray, objects: np.ndarray) -> np.ndarray:
    return np.where(objects > 0, objects, ground)


def _ego_masks(pack: Pack, cams: list, ticks: list) -> dict:
    """cam -> (H,W) bool, True where the GT semantic is vehicle in >= EGO_FRAC of the frames."""
    veh, out = TRAIN_CLASSES.index("vehicle"), {}
    for cam in cams:
        n, hits = 0, 0
        for tick in ticks:
            gt = pack.image("raw", "sem_" + cam[4:], tick)
            if gt is not None:
                hits, n = hits + (CARLA_TAG_TO_TRAIN[gt] == veh), n + 1
        out[cam] = hits >= EGO_FRAC * n if n else np.zeros(pack.image("raw", cam, ticks[0]).size[::-1], bool)
    return out


def run(pack_dir: Path, model: Path, device: str = "cpu", cells: int = 200) -> dict:
    from hybrid_av.perception.segmentation_torch import build

    pack = Pack(pack_dir)
    mounts, fov = _rig(pack_dir)
    cams = [c for c in SURROUND_CAMS if c in pack.manifest.get("cameras", [])]
    cfg = {
        **yaml.safe_load(_SEG_CFG.read_text()),
        "weights": str(model),
        "device": device,
        "name": "pidnet_s",
    }
    im = pack.image("raw", cams[0], pack.ticks()[0])
    h, w = im.height, im.width
    # native size (rounded to PIDNet's stride 8), as in training/eval; the config's 720x1280 upscales 800x450 and wrecks road
    cfg["input_hw"] = [round(h / 8) * 8, round(w / 8) * 8]
    seg = build(cfg)
    rng, cols, bev, t0 = pack.manifest["bev_range"], {}, {}, time.time()
    ticks = pack.ticks()
    masks = _ego_masks(pack, cams, ticks)
    for cam, m in masks.items():
        _save_image(pack_dir / "outputs" / f"ego_mask_{cam}", m.astype(np.uint8) * 255)
    conf = {c: np.zeros((len(TRAIN_CLASSES),) * 2, np.int64) for c in cams}
    has_det = pack.has("detections")
    for tick in ticks:
        pred_b, gt_b, row = {}, {}, {}
        for cam in cams:
            img = pack.image("raw", cam, tick)
            if img is None:
                continue
            pred = seg(np.asarray(img))
            _save_image(pack_dir / _SUB["out"] / cam / f"{tick:06d}", pred)
            gt = pack.image("raw", "sem_" + cam[4:], tick)
            if gt is None:
                continue
            gt = CARLA_TAG_TO_TRAIN[gt]
            ego = masks[cam]
            ok = (gt != IGNORE_ID) & ~ego
            n = len(TRAIN_CLASSES)
            row[f"seg_miou_{cam}"] = float(
                np.nanmean(seg_iou(np.where(ok, pred, IGNORE_ID), np.where(ok, gt, IGNORE_ID), n))
            )
            conf[cam] += np.bincount(gt[ok].astype(int) * n + pred[ok], minlength=n * n).reshape(n, n)
            pred_b[cam], gt_b[cam] = np.where(ego, 0, GROUND_ID[pred]), np.where(ok, GROUND_ID[gt], 0)
        if pred_b:
            c, g = (clear_ego(bev_from_cameras(x, mounts, cells, rng, fov), rng) for x in (pred_b, gt_b))
            actors, dets = pack.get("actors", tick), pack.get("detections", tick)
            if actors is not None and len(actors):  # actors: id cls x y z l w h yaw
                lidar = pack.get("lidar", tick)  # only boxes the LiDAR sees (the scored GT)
                actors = actors[actors_visible(lidar, actors)] if lidar is not None else actors
                g = clear_ego(_paint(g, boxes_bev(_boxes(actors, [2, 3, 5, 6, 8, 1]), cells, rng)), rng)
            if dets is not None and len(dets):  # detections: x y z l w h yaw score cls
                c = clear_ego(_paint(c, boxes_bev(_boxes(dets, [0, 1, 3, 4, 6, 8]), cells, rng)), rng)
            bev.setdefault(tick // SHARD, {}).update({f"costmap@{tick}": c, f"bev_gt@{tick}": g})
            iou = dict(zip(BEV_NAMES, seg_iou(c, g, _NSEG), strict=True))
            row.update({f"iou_{n}": v if has_det or n not in CLASSES else np.nan for n, v in iou.items()})
        cols[tick] = row
    (pack_dir / "outputs" / "seg_confusion.json").write_text(
        json.dumps({c: m.tolist() for c, m in conf.items()}, indent=1)
    )
    for k, arrays in bev.items():
        np.savez_compressed(pack_dir / "outputs" / f"bev_{k:04d}.npz", **arrays)
    _update(pack_dir, pack, cols, cams)
    n = max(len(cols), 1)
    print(f"{(time.time() - t0) / n:.1f} s per tick over {n} ticks")
    return cols


def _update(pack_dir: Path, pack: Pack, cols: dict, cams: list) -> None:
    f = pack_dir / "metrics_per_tick.csv"
    rows = list(csv.DictReader(f.open()))
    names = list(rows[0]) + [
        c for c in dict.fromkeys(k for r in cols.values() for k in r) if c not in rows[0]
    ]
    for r in rows:
        r.update({k: repr(v) for k, v in cols.get(int(r["tick"]), {}).items()})
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, names, restval="")
        w.writeheader()
        w.writerows(rows)
    m = pack.manifest
    streams = sorted({*m["streams"], "segmentation", "costmap", "bev_gt"})
    m.update(streams=streams, seg_cameras=cams, missing=[s for s in m["missing"] if s not in streams])
    (pack_dir / "manifest.json").write_text(json.dumps(m, indent=2))
    pack = Pack(pack_dir)
    mj = json.loads((pack_dir / "metrics.json").read_text())
    new = summarize(
        lambda c: pack._cols.get(c, np.full(len(pack.frames), np.nan)), len(pack.frames), m["bars"]
    )
    mj["summary"].update({k: v for k, v in new.items() if k.startswith(("seg_miou", "bev_iou"))})
    (pack_dir / "metrics.json").write_text(json.dumps(mj, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    ap.add_argument("--bev-cells", type=int, default=200)
    a = ap.parse_args(argv)
    run(a.pack, a.model, a.device, a.bev_cells)


if __name__ == "__main__":
    main()
