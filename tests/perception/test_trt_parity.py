"""TensorRT vs PyTorch parity and isolated latency on the held-out test split (G3 Task 5; pod only).

Needs the engines and checkpoints named in configs/perception/*.yaml and the datasets under
$SEG_DATA (default /workspace/datasets/seg) and $DET_DATA (default /workspace/datasets/det).
Latency JSON goes to $PARITY_OUT (default /workspace/runs/g3/trt_latency.json).
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("tensorrt")
pytestmark = pytest.mark.gpu

from hybrid_av.geometry import iou_3d
from hybrid_av.perception.trt_common import engine_path

CFGS = Path(__file__).resolve().parents[2] / "configs/perception"
SEG = Path(os.environ.get("SEG_DATA", "/workspace/datasets/seg"))
DET = Path(os.environ.get("DET_DATA", "/workspace/datasets/det"))
OUT = Path(os.environ.get("PARITY_OUT", "/workspace/runs/g3/trt_latency.json"))
N_FRAMES, N_RUNS = 100, 500


def _cfg(name: str) -> dict:
    cfg = yaml.safe_load((CFGS / name).read_text())
    for k in ("checkpoint", "weights", "engine"):
        if k == "engine" and k in cfg:
            cfg[k] = str(engine_path(cfg))
        if k in cfg and not Path(cfg[k]).exists():
            pytest.skip(f"{cfg[k]} missing")
    return cfg


def _ids(root: Path) -> list[str]:
    f = root / "ImageSets" / "test.txt"
    if not f.exists():
        pytest.skip(f"{f} missing")
    return f.read_text().split()[:N_FRAMES]


def _latency(fn, arg) -> dict:
    for _ in range(20):
        fn(arg)
    ms = []
    for _ in range(N_RUNS):
        t = time.perf_counter()
        fn(arg)  # both backends synchronise before returning
        ms.append((time.perf_counter() - t) * 1e3)
    return {"p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99)), "runs": N_RUNS}


def _record(key: str, value: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**cur, key: value}, indent=1))


def test_segmentation_trt_matches_torch():
    from hybrid_av.perception import segmentation_torch, segmentation_trt

    cfg = _cfg("segmentation.yaml")
    ref, trt = segmentation_torch.build(cfg), segmentation_trt.build(cfg)
    agree, first = [], None
    for i in _ids(SEG):
        rgb = np.array(Image.open(SEG / "images" / f"{i}.png").convert("RGB"))
        first = rgb if first is None else first
        agree.append(float((ref(rgb) == trt(rgb)).mean()))
    assert np.mean(agree) >= 0.99, f"pixel agreement {np.mean(agree):.4f}"
    _record("segmentation", {"agreement": float(np.mean(agree)), **_latency(trt, first)})


def test_detection_trt_matches_torch():
    from hybrid_av.perception import detection_torch, detection_trt

    cfg = _cfg("detection3d.yaml")
    ref, trt = detection_torch.build(cfg), detection_trt.build(cfg)
    ious, dscore, n_ref, first = [], [], 0, None
    for i in _ids(DET):
        pts = np.load(DET / "points" / f"{i}.npy")
        first = pts if first is None else first
        a, b = ref(pts), trt(pts)
        n_ref += len(a)
        for box in a:
            same = [(iou_3d(box, o), o) for o in b if o.cls == box.cls]
            if same:
                iou, o = max(same, key=lambda t: t[0])
                ious.append(iou)
                dscore.append(abs(box.score - o.score))
    assert ious, "TensorRT detector found nothing torch found"
    assert len(ious) / n_ref >= 0.95, f"matched {len(ious)} of {n_ref} torch boxes"
    assert np.mean(ious) >= 0.95, f"mean matched IoU {np.mean(ious):.3f}"
    assert max(dscore) < 0.05, f"max score diff {max(dscore):.3f}"
    _record(
        "detection",
        {"mean_iou": float(np.mean(ious)), "max_score_diff": float(max(dscore)), **_latency(trt, first)},
    )
