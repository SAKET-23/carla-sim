import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hybrid_av.perception.segmentation_torch import load_segmentation_model

_S = Path(__file__).resolve().parents[2] / "scripts"
CFG = Path(__file__).resolve().parents[2] / "configs/perception/segmentation.yaml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dataset(root: Path):
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(2):
        Image.fromarray(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(root / f"images/{i:06d}.png")
        lab = rng.integers(0, 8, (64, 128), dtype=np.uint8)
        lab[:4] = 255
        Image.fromarray(lab).save(root / f"labels/{i:06d}.png")


def test_train_one_step_then_eval_and_strict_load(tmp_path, capsys):
    ts = _load("train_segmenter")
    _dataset(tmp_path / "d")
    (tmp_path / "d/ImageSets").mkdir()
    (tmp_path / "d/ImageSets/val.txt").write_text("000000 000001\n")
    common = ["--config", str(CFG), "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o")]
    ts.main([*common, "--init", "none", "--epochs", "1", "--batch", "2", "--crop", "64", "64",
             "--workers", "0", "--device", "cpu"])  # fmt: skip
    assert "val epoch 1 miou " in capsys.readouterr().out
    ts.main([*common, "--eval", "--split", "train", "--device", "cpu"])  # no val/test split: reuse train
    res = json.loads((tmp_path / "o/eval_train.json").read_text())
    assert set(res["iou"]) >= {"road", "sky"} and 0.0 <= res["miou"] <= 1.0
    model = load_segmentation_model({"name": "pidnet_s", "weights": str(tmp_path / "o/seg.pth")})
    assert model.eval()(torch.zeros(1, 3, 64, 128)).shape == (1, 8, 8, 16)


def test_evaluate_returns_confusion(tmp_path):
    ts = _load("train_segmenter")
    _dataset(tmp_path / "d")
    cfg = {"mean": [0.5] * 3, "std": [0.5] * 3}
    data = ts.SegData(tmp_path / "d", "train", cfg["mean"], cfg["std"])
    res = ts.evaluate(ts.build_model(augment=False), data, "cpu")
    conf = np.array(res["confusion"])
    assert conf.shape == (8, 8)
    labels = np.stack([np.array(Image.open(tmp_path / f"d/labels/{i:06d}.png")) for i in range(2)])
    assert conf.sum() == (labels != 255).sum()
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    for k, name in enumerate(ts.TRAIN_CLASSES):
        want = res["iou"][name]
        assert (
            (np.isnan(want) and union[k] == 0)
            or want == np.float32(conf[k, k] / union[k]).item()
            or (abs(want - conf[k, k] / union[k]) < 1e-6)
        )


def _strong_sample(ts, root, crop=(100, 200), seed=0, aug="strong"):
    import random

    random.seed(seed)
    return ts.SegData(root, "train", [0.5] * 3, [0.5] * 3, crop, aug=aug)[0]


def test_strong_aug_keeps_shapes_and_ignore(tmp_path):
    ts = _load("train_segmenter")
    _dataset(tmp_path / "d")
    img, lab = _strong_sample(
        ts, tmp_path / "d"
    )  # crop larger than every scaled image: padded (the flip may move the right pad to the left)
    assert img.shape == (3, 100, 200) and lab.shape == (100, 200)
    assert (lab[-1] == 255).all() and ((lab[:, -1] == 255).all() or (lab[:, 0] == 255).all())
    assert torch.isfinite(img).all()


def test_rail_bars_leave_labels_unchanged(tmp_path, monkeypatch):
    ts = _load("train_segmenter")
    _dataset(tmp_path / "d")
    monkeypatch.setattr(ts, "RAIL_P", 1.0)
    _, lab_basic = _strong_sample(ts, tmp_path / "d", aug="basic")
    _, lab_rail = _strong_sample(ts, tmp_path / "d")
    assert torch.equal(lab_basic, lab_rail)
    import random

    random.seed(3)
    img = torch.ones(3, 40, 120)
    out = ts.rail_bars(img)
    dark_cols = (out < 1).all(dim=(0, 1))
    assert out.shape == img.shape and dark_cols.sum() >= 2 * 8  # at least two bars, 8 px wide
    assert (out[:, :, ~dark_cols] == 1).all() and (
        out[:, :, dark_cols] < 1
    ).all()  # whole columns, nothing else


def test_aug_is_seeded(tmp_path):
    ts = _load("train_segmenter")
    _dataset(tmp_path / "d")
    a, b = (_strong_sample(ts, tmp_path / "d", seed=5) for _ in range(2))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    c = _strong_sample(ts, tmp_path / "d", seed=6)
    assert not torch.equal(a[0], c[0])


def test_aug_flag_reaches_dataset(tmp_path, monkeypatch):
    ts = _load("train_segmenter")
    seen = []
    orig = ts.SegData
    monkeypatch.setattr(ts, "SegData", lambda *a, **k: seen.append(k.get("aug")) or orig(*a, **k))
    _dataset(tmp_path / "d")
    ts.main(["--config", str(CFG), "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o"), "--init", "none",
             "--epochs", "1", "--batch", "2", "--crop", "64", "64", "--workers", "0", "--device", "cpu",
             "--aug", "strong"])  # fmt: skip
    assert "strong" in seen
