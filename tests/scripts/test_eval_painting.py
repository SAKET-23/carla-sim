import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.perception.base import Box3D
from hybrid_av.perception.datasets.carla_kitti_writer import DetectionWriter, FrameExtras
from hybrid_av.types import ObjectClass

_S = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _car(x, y=0.0, s=1.0):
    return Box3D(x, y, 0.8, 4.0, 2.0, 1.6, 0.0, ObjectClass.CAR, s)


def _setup(tmp_path, variants):
    ev = _load("eval_detection")
    data = tmp_path / "d"
    w = DetectionWriter(data)
    w.write_frame(0, np.zeros((1, 4)), [_car(10), _car(40)])
    w.write_split("test", [0])
    runs = {}
    for name, boxes in variants.items():
        d = tmp_path / name / "test"
        d.mkdir(parents=True)
        ev.write_predictions(d / "000000.txt", boxes)
        runs[name] = tmp_path / name
    return data, runs


def test_eval_painting_table_columns(tmp_path):
    data, runs = _setup(
        tmp_path, {"unpainted": [_car(10, s=0.9)], "scores": [_car(10, s=0.9), _car(40, s=0.8)]}
    )
    out = tmp_path / "table.md"
    arg = ",".join(f"{k}={v}" for k, v in runs.items())
    _load("eval_painting").main(["--runs", arg, "--labels", str(data), "--splits", "test", "--out", str(out)])
    lines = out.read_text().splitlines()
    assert [c.strip() for c in lines[0].strip("|").split("|")] == [
        "class",
        "range",
        "unpainted test",
        "scores test",
    ]
    rows = {tuple(c.strip() for c in ln.strip("|").split("|")[:2]): ln for ln in lines[2:]}
    # Car at IoU 0.5 and 0.7, Pedestrian and Cyclist at 0.25, each at <=30 m and <=50 m
    assert len(rows) == 8 and ("Car@0.5", "<=50 m") in rows and ("Pedestrian@0.25", "<=30 m") in rows
    cells = [c.strip() for c in rows[("Car@0.5", "<=30 m")].strip("|").split("|")]
    assert cells[2:] == ["1.000", "1.000"]  # the car at 40 m is outside the 30 m bin
    cells = [c.strip() for c in rows[("Car@0.5", "<=50 m")].strip("|").split("|")]
    assert float(cells[2]) < float(cells[3]) == 1.0


def test_eval_painting_missing_variant_is_an_error(tmp_path):
    data, runs = _setup(tmp_path, {"unpainted": [_car(10)]})
    with pytest.raises(SystemExit, match="scores"):
        _load("eval_painting").main(
            ["--runs", f"unpainted={runs['unpainted']},scores={tmp_path / 'nope'}", "--labels", str(data),
             "--splits", "test", "--out", str(tmp_path / "t.md")]
        )  # fmt: skip


def test_profile_pipeline_keys_and_order(tmp_path):
    root = tmp_path / "frames"
    w = DetectionWriter(root)
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    for i in range(2):
        ex = FrameExtras(
            left_rgb=np.zeros((12, 16, 3), np.uint8), right_rgb=np.zeros((12, 16, 3), np.uint8),
            depth=np.ones((12, 16), np.float32), instance=np.zeros((12, 16), np.uint16),
            semantic=np.zeros((12, 16), np.uint8),
            calib={"K": [[10, 0, 8], [0, 10, 6], [0, 0, 1]], "T_cam_base": T, "baseline": 0.54, "rig_hash": "x",
                   "weather": {}, "speeds": {}},
        )  # fmt: skip
        w.write_frame(i, np.random.default_rng(i).uniform(-5, 20, (200, 4)).astype(np.float32), [], ex)
    out = tmp_path / "p.json"
    _load("profile_pipeline").main(["--frames", str(root), "--paint", "onehot", "--backend", "gt",
                                    "--runs", "12", "--out", str(out)])  # fmt: skip
    res = json.loads(out.read_text())
    for key in ("segmentation", "painting", "detection", "total"):
        assert 0 <= res[key]["p50_ms"] <= res[key]["p99_ms"], key
    assert res["runs"] == 12 and res["paint"] == "onehot"
