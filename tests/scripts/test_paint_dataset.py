import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.perception.datasets.carla_kitti_writer import DetectionWriter, FrameExtras

_S = Path(__file__).resolve().parents[2] / "scripts"
R_OPT = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)  # base_link (x fwd, y left, z up) -> optical


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dataset(root, n=2):
    w = DetectionWriter(root)
    T = np.eye(4)
    T[:3, :3] = R_OPT
    K = np.array([[40.0, 0, 32], [0, 40.0, 24], [0, 0, 1]])
    for i in range(n):
        sem = np.zeros((48, 64), np.uint8)
        sem[:, 32:] = 2  # right half vehicle, left half road
        pts = np.array([[10, 1.0, 0, 0.5], [10, -1.0, 0, 0.5], [-5, 0, 0, 0.5], [10, 40, 0, 0.5]], np.float32)
        ex = FrameExtras(
            left_rgb=np.zeros((48, 64, 3), np.uint8), right_rgb=np.zeros((48, 64, 3), np.uint8),
            depth=np.full((48, 64), 10.0, np.float32), instance=np.zeros((48, 64), np.uint16), semantic=sem,
            calib={"K": K, "T_cam_base": T, "baseline": 0.54, "rig_hash": "x", "weather": {}, "speeds": {}},
        )  # fmt: skip
        w.write_frame(i, pts, [], ex)
    w.write_split("train", range(n))


def test_paint_dataset_oracle_two_frames(tmp_path):
    src, out = tmp_path / "det", tmp_path / "det_oracle"
    _dataset(src)
    _load("paint_dataset").main(["--data", str(src), "--mode", "oracle", "--out", str(out)])
    for i in range(2):
        got = np.load(out / f"points/{i:06d}.npy")
        assert got.shape == (4, 13) and got.dtype == np.float32
        np.testing.assert_array_equal(got[:, :4], np.load(src / f"points/{i:06d}.npy"))
        # y = +1 is left of the camera axis (image left, road id 0); y = -1 right (vehicle id 2)
        assert got[0, 4 + 0] == 1 and got[1, 4 + 2] == 1 and got[0, -1] == got[1, -1] == 1
        assert (got[2:, 4:] == 0).all()  # behind the camera / outside the image: unpainted
    assert (out / "labels").resolve() == (src / "labels").resolve()
    assert (out / "ImageSets").resolve() == (src / "ImageSets").resolve()


def test_paint_dataset_depth_gate_drops_occluded(tmp_path):
    src, out = tmp_path / "det", tmp_path / "det_gate"
    _dataset(src, 1)
    np.save(
        src / "depth/000000.npy", np.full((48, 64), 4.0, np.float16)
    )  # surface 6 m in front of the points
    _load("paint_dataset").main(["--data", str(src), "--mode", "oracle", "--out", str(out), "--depth-gate"])
    assert (np.load(out / "points/000000.npy")[:, -1] == 0).all()


def test_paint_dataset_rejects_unknown_mode(tmp_path):
    with pytest.raises(SystemExit):
        _load("paint_dataset").main(["--data", str(tmp_path), "--mode", "nope", "--out", str(tmp_path / "o")])
