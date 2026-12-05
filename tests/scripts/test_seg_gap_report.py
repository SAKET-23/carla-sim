import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

_S = Path(__file__).resolve().parents[2] / "scripts"
FIX = Path(__file__).resolve().parent.parent / "fixtures/seg_gap"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gap_report_low_frame_runs():
    gap = _load("seg_gap_report")
    runs, n = gap.low_runs(FIX / "test_town10hd_per_frame_iou.csv", 0.4)
    assert n == 500 and sum(len(r) for r in runs) == 65  # ids step by 2: adjacent CSV rows form a run
    worst = min(runs, key=lambda r: min(m for _, m in r))
    assert [i for i, _ in worst] == ["000478", "000480", "000482", "000484"]
    assert min(worst, key=lambda r: r[1]) == ("000482", 0.1231)
    text = gap.report(FIX / "test_town10hd_per_frame_iou.csv", FIX / "hist_train.json")
    assert "65 of 500" in text and "000478" in text and "0.1231" in text


def test_gap_report_class_shares():
    gap = _load("seg_gap_report")
    shares = gap.class_shares(json.loads((FIX / "hist_train.json").read_text()))
    assert shares["person"] < 0.005 and abs(shares["person"] - 0.0004) < 1e-4
    assert abs(sum(shares.values()) - 1.0) < 1e-9  # the ignore id 255 is excluded


def test_gap_report_top_confusions():
    gap = _load("seg_gap_report")
    conf = np.zeros((8, 8), np.int64)
    conf[0, 0], conf[0, 4], conf[0, 1] = 800, 150, 50  # road -> static_obstacle dominant
    conf[2, 2], conf[2, 4] = 90, 10
    top = gap.top_confusions(conf, 3)
    assert top[0] == ("road", "static_obstacle", 0.15)
    assert [t[:2] for t in top] == [
        ("road", "static_obstacle"),
        ("vehicle", "static_obstacle"),
        ("road", "sidewalk"),
    ]
    md = gap.report(FIX / "test_town10hd_per_frame_iou.csv", FIX / "hist_train.json", confusion=conf)
    assert md.index("road -> static_obstacle") < md.index("road -> sidewalk")
    assert "15.0 % of road pixels" in md


def _blocky(rng, h, w, block=16):
    return np.kron(rng.integers(0, 8, (h // block, w // block)), np.ones((block, block), int)).astype(
        np.uint8
    )


def test_confusion_from_strip_roundtrip(tmp_path):
    gap, viz = _load("seg_gap_report"), _load("viz_segmentation")
    rng = np.random.default_rng(0)
    h, w = 352, 640  # panels are 640 wide: no resize, block edges stay on the JPEG grid
    rgb = rng.integers(
        0, 120, (h, w, 3), dtype=np.uint8
    )  # dark texture: mid-grey pixels would look like ignore
    lab = _blocky(rng, h, w)
    pred = np.where(rng.random((h // 16, w // 16)).repeat(16, 0).repeat(16, 1) < 0.8, lab, _blocky(rng, h, w))
    viz.strip(rgb, pred, lab).save(tmp_path / "s.jpg", quality=90)
    got = gap.confusion_from_strip(np.array(Image.open(tmp_path / "s.jpg")))
    true = viz.confusion(lab, pred)
    assert got.shape == (8, 8) and got.dtype == np.int64
    assert abs(np.trace(got) / got.sum() - np.trace(true) / true.sum()) < 0.02
    assert np.nanmax(np.abs(viz.iou_from_conf(got) - viz.iou_from_conf(true))) < 0.03


def test_gap_report_strips_check_against_summary(tmp_path):
    gap, viz = _load("seg_gap_report"), _load("viz_segmentation")
    rng = np.random.default_rng(1)
    frames = tmp_path / "segviz/frames"
    frames.mkdir(parents=True)
    h, w = 352, 640
    lab = _blocky(rng, h, w)
    viz.strip(rng.integers(0, 120, (h, w, 3), dtype=np.uint8), lab, lab).save(
        frames / "000000.jpg", quality=90
    )
    iou = viz.iou_from_conf(viz.confusion(lab, lab))
    (tmp_path / "segviz/summary.json").write_text(
        json.dumps({"iou": dict(zip(gap.TRAIN_CLASSES, iou.tolist()))})
    )
    md = gap.report(FIX / "test_town10hd_per_frame_iou.csv", FIX / "hist_train.json", strips=frames)
    assert "approximate confusion" in md and "within 0.05" in md
    out = tmp_path / "r.md"
    gap.main(["--per-frame", str(FIX / "test_town10hd_per_frame_iou.csv"), "--hist", str(FIX / "hist_train.json"),
              "--strips", str(frames), "--out", str(out)])  # fmt: skip
    assert out.read_text().startswith("# ")
