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
