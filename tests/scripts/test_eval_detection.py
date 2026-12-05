import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.perception.base import Box3D
from hybrid_av.perception.datasets.carla_kitti_writer import DetectionWriter
from hybrid_av.types import ObjectClass

_S = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _car(x, y=0.0, s=1.0):
    return Box3D(x, y, 0.8, 4.0, 2.0, 1.6, 0.0, ObjectClass.CAR, s)


def test_cli_reproduces_hand_computed_ap(tmp_path):
    ev = _load("eval_detection")
    data, pred = tmp_path / "d", tmp_path / "p"
    w = DetectionWriter(data)
    w.write_frame(0, np.zeros((1, 4)), [_car(10), _car(30)])  # the two hand-made frames
    w.write_frame(1, np.zeros((1, 4)), [])
    w.write_split("test", [0, 1])
    pred.mkdir()
    ev.write_predictions(pred / "000000.txt", [_car(10, s=0.9), _car(20, y=10, s=0.8), _car(30, s=0.7)])
    ev.main(["--pred", str(pred), "--labels", str(data), "--split", "test"])
    res = json.loads((pred / "detection_ap.json").read_text())["ap_r40"]
    assert res["Car"] == pytest.approx(0.8333, abs=1e-3) and res["Pedestrian"] == 0.0


def test_eval_detection_extra_channels(tmp_path, monkeypatch):
    from dataclasses import dataclass

    from hybrid_av.perception import detection_torch

    ev = _load("eval_detection")
    data = tmp_path / "d"
    w = DetectionWriter(data)
    painted = np.zeros((3, 13), np.float32)
    w.write_frame(0, painted, [_car(10), _car(30)])  # two hand-made painted frames (N, 13)
    w.write_frame(1, painted, [])
    w.write_split("test", [0, 1])
    seen = []

    @dataclass
    class Cfg:
        score_thresh: float = 0.0

    class Fake:
        cfg = Cfg()

        def __call__(self, pts):
            assert pts.shape[1] == 13
            return [_car(10, s=0.9), _car(20, y=10, s=0.8), _car(30, s=0.7)] if pts is not None else []

    monkeypatch.setattr(
        detection_torch, "build", lambda cfg: seen.append(cfg["pillars"]["extra_channels"]) or Fake()
    )
    ck = tmp_path / "x.pth"
    ck.write_bytes(b"")
    ev.main(["--predict", "--checkpoint", str(ck), "--data", str(data), "--out", str(tmp_path / "p"),
             "--extra-channels", "9"])  # fmt: skip
    assert seen == [9]
    # frame 1 has no ground truth: its three predictions are false positives, so only compare frame 0's AP
    (tmp_path / "p/000001.txt").write_text("")
    ev.main(["--pred", str(tmp_path / "p"), "--labels", str(data), "--split", "test"])
    res = json.loads((tmp_path / "p/detection_ap.json").read_text())["ap_r40"]
    assert res["Car"] == pytest.approx(0.8333, abs=1e-3)


def test_eval_detection_range_bins(tmp_path):
    ev = _load("eval_detection")
    data, pred = tmp_path / "d", tmp_path / "p"
    w = DetectionWriter(data)
    w.write_frame(0, np.zeros((1, 4)), [_car(40)])
    w.write_split("test", [0])
    pred.mkdir()
    ev.write_predictions(pred / "000000.txt", [_car(40)])
    assert ev.evaluate(pred, data, "test", max_range=50.0)["Car"] == pytest.approx(1.0)
    assert ev.evaluate(pred, data, "test", max_range=30.0)["Car"] == 0.0  # no ground truth inside 30 m
    ev.main(["--pred", str(pred), "--labels", str(data), "--max-range", "30", "--max-range", "50"])
    by = json.loads((pred / "detection_ap.json").read_text())["by_range"]
    assert by["30"]["Car"] == 0.0 and by["50"]["Car"] == pytest.approx(1.0)
