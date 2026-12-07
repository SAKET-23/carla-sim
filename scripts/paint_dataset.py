"""Paint a detection dataset (X5 A11): add camera class scores to every LiDAR point, into a separate dataset root.

paint_dataset.py --data DIR --mode {onehot,scores,oracle} --out ROOT [--seg-config YAML] [--depth-gate]
ROOT/points/*.npy are (N, 13) float32 (x, y, z, intensity, 8 class scores, painted flag); ROOT/labels and
ROOT/ImageSets are symlinks to DIR, so every OpenPCDet tool that reads <root>/points works unchanged.
onehot and scores run the segmenter of --seg-config on images/left; oracle reads semantic/ (train ids).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hybrid_av.perception.classes import TRAIN_CLASSES
from hybrid_av.perception.painting import one_hot_scores, paint_points
from hybrid_av.sensors.calibration import Pinhole


def _scores(mode: str, root: Path, idx: str, seg) -> np.ndarray:
    if mode == "oracle":
        return one_hot_scores(np.array(Image.open(root / f"semantic/{idx}.png")), len(TRAIN_CLASSES))
    rgb = np.array(Image.open(root / f"images/left/{idx}.png").convert("RGB"))
    if mode == "onehot":
        return one_hot_scores(seg(rgb), len(seg.classes))
    return seg.scores(rgb)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--mode", choices=("onehot", "scores", "oracle"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seg-config", type=Path, default=Path("configs/perception/segmentation.yaml"))
    ap.add_argument(
        "--depth-gate", action="store_true", help="reject points more than 1 m off the depth image"
    )
    a = ap.parse_args(argv)
    seg = None
    if a.mode != "oracle":
        from hybrid_av.perception.base import make_segmenter

        seg = make_segmenter(yaml.safe_load(a.seg_config.read_text()))
    (a.out / "points").mkdir(parents=True, exist_ok=True)
    for name in ("labels", "ImageSets"):
        link = a.out / name
        if not link.is_symlink():
            os.symlink((a.data / name).resolve(), link)
    for f in sorted((a.data / "points").glob("*.npy")):
        idx = f.stem
        calib = json.loads((a.data / f"calib/{idx}.json").read_text())
        scores = _scores(a.mode, a.data, idx, seg)
        K = np.array(calib["K"])
        cam = Pinhole(K[0, 0], K[1, 1], K[0, 2], K[1, 2], scores.shape[1], scores.shape[0])
        depth = np.load(a.data / f"depth/{idx}.npy").astype(np.float32) if a.depth_gate else None
        painted = paint_points(np.load(f), scores, cam, np.array(calib["T_cam_base"]), depth)
        np.save(a.out / "points" / f.name, painted)
    print(f"painted {len(list((a.out / 'points').glob('*.npy')))} frames ({a.mode}) into {a.out}")


if __name__ == "__main__":
    main()
