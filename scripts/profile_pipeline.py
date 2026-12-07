"""Serial pipeline timing (X5 A12): segmentation -> painting -> detection, p50 and p99 in ms over --runs frames.

profile_pipeline.py --frames DIR --paint {none,onehot,scores} --backend {gt,torch,trt} --out JSON [--runs 500]
DIR is a dataset root with the A11 channels (points/, images/left/, calib/). `gt` times the plumbing only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hybrid_av.perception.base import make_detector, make_segmenter
from hybrid_av.perception.painting import one_hot_scores, paint_points
from hybrid_av.sensors.calibration import Pinhole

CFGS = Path(__file__).resolve().parents[1] / "configs/perception"
PAINT_COLUMNS = 9  # 8 class scores + the painted flag


def _load_frames(root: Path, n: int):
    out = []
    for f in sorted((root / "points").glob("*.npy"))[:n]:
        calib = json.loads((root / f"calib/{f.stem}.json").read_text())
        rgb = np.array(Image.open(root / f"images/left/{f.stem}.png").convert("RGB"))
        K = np.array(calib["K"])
        cam = Pinhole(K[0, 0], K[1, 1], K[0, 2], K[1, 2], rgb.shape[1], rgb.shape[0])
        out.append((np.load(f), rgb, cam, np.array(calib["T_cam_base"])))
    if not out:
        raise SystemExit(f"no frames under {root / 'points'}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--paint", choices=("none", "onehot", "scores"), default="scores")
    ap.add_argument("--backend", choices=("gt", "torch", "trt"), default="torch")
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--seg-config", type=Path, default=CFGS / "segmentation.yaml")
    ap.add_argument("--det-config", type=Path, default=CFGS / "detection3d.yaml")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    seg_cfg = {**yaml.safe_load(a.seg_config.read_text()), "backend": a.backend}
    det_cfg = {**yaml.safe_load(a.det_config.read_text()), "backend": a.backend}
    if a.paint != "none":
        det_cfg["pillars"] = {**det_cfg["pillars"], "extra_channels": PAINT_COLUMNS}
    seg, det = make_segmenter(seg_cfg), make_detector(det_cfg)
    frames = _load_frames(a.frames, 50)

    def run(frame):
        pts, rgb, cam, T = frame
        t0 = time.perf_counter()
        if a.paint == "none":
            scores = None
        elif a.paint == "onehot":
            scores = one_hot_scores(seg(rgb), len(seg.classes))
        else:
            scores = seg.scores(rgb)
        t1 = time.perf_counter()
        painted = pts if scores is None else paint_points(pts, scores, cam, T)
        t2 = time.perf_counter()
        det(painted)
        t3 = time.perf_counter()
        return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3]

    for f in frames[:5]:  # warm-up: lazy init, caches, cuda context
        run(f)
    ms = np.array([run(frames[i % len(frames)]) for i in range(a.runs)])
    ms = np.column_stack([ms, ms.sum(1)])
    res = {
        k: {"p50_ms": float(np.percentile(ms[:, i], 50)), "p99_ms": float(np.percentile(ms[:, i], 99))}
        for i, k in enumerate(("segmentation", "painting", "detection", "total"))
    }
    a.out.write_text(json.dumps({**res, "runs": a.runs, "paint": a.paint, "backend": a.backend}, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
