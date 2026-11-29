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
