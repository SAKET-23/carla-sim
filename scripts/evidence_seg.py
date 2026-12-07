"""Offline pass over a CARLA evidence pack: segment the 6 surround cameras and fuse a flat-ground BEV (L3 layout).

  evidence_seg.py --pack DIR --model seg.pth [--device cpu|mps] [--bev-cells 200]
Writes outputs/seg/<cam>/<tick>.png (PIDNet train-class ids), outputs/bev_NNNN.npz ("costmap" = BEV of the prediction,
"bev_gt" = same projection of the semantic GT cameras raw/cam/sem_<F..RR>), and updates manifest.json,
metrics_per_tick.csv (seg_miou_<cam>, iou_<class>) and metrics.json. BEV ids: 1 Car (vehicle), 4 Pedestrian (person),
0 everything else; Truck and Cyclist are not separable by the 8 training classes, so their IoU stays NaN.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.perception.classes import CARLA_TAG_TO_TRAIN, IGNORE_ID, TRAIN_CLASSES
from hybrid_av.viz.evidence.ipm import bev_from_cameras
from hybrid_av.viz.evidence.metrics import CLASSES, SURROUND_CAMS, seg_iou
from hybrid_av.viz.evidence.pack import _NSEG, _SUB, SHARD, Pack, _save_image
from hybrid_av.viz.evidence.tickmetrics import summarize

ROAD = TRAIN_CLASSES.index("road")
BEV_ID = np.zeros(256, np.uint8)  # train class -> BEV id
BEV_ID[TRAIN_CLASSES.index("vehicle")], BEV_ID[TRAIN_CLASSES.index("person")] = 1, 4
_SEG_CFG = Path(__file__).resolve().parents[1] / "configs/perception/segmentation.yaml"


def _rig(pack_dir: Path):
    mounts, fov = {}, 90.0
    for s in yaml.safe_load((pack_dir / "rig.yaml").read_text())["sensors"]:
        if s["id"] in SURROUND_CAMS:
            m = s["mount"]
            mounts[s["id"]], fov = (m["x"], m["y"], m["z"], m["yaw"]), float(s["attributes"]["fov"])
    return mounts, fov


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
    for tick in pack.ticks():
        pred_b, gt_b, road_p, road_g, row = {}, {}, {}, {}, {}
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
            ok = gt != IGNORE_ID
            row[f"seg_miou_{cam}"] = float(
                np.nanmean(seg_iou(np.where(ok, pred, IGNORE_ID), gt, len(TRAIN_CLASSES)))
            )
            pred_b[cam], gt_b[cam] = BEV_ID[pred], np.where(ok, BEV_ID[gt], 0)
            road_p[cam], road_g[cam] = (pred == ROAD).astype(np.uint8), (gt == ROAD).astype(np.uint8)
        if pred_b:
            c, g = (bev_from_cameras(x, mounts, cells, rng, fov) for x in (pred_b, gt_b))
            rp, rg = (bev_from_cameras(x, mounts, cells, rng, fov) for x in (road_p, road_g))
            row["iou_road"] = float(
                seg_iou(rp, rg, 2)[1]
            )  # flat-ground IPM is valid for road, not for objects
            bev.setdefault(tick // SHARD, {}).update({f"costmap@{tick}": c, f"bev_gt@{tick}": g})
            row.update({f"iou_{n}": v for n, v in zip(("bg", *CLASSES), seg_iou(c, g, _NSEG), strict=True)})
        cols[tick] = row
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
