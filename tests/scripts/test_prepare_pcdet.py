import importlib.util
import pickle
from pathlib import Path

import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.perception.datasets.carla_kitti_writer import DetectionWriter
from hybrid_av.types import ObjectClass

_S = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_writes_infos_and_gt_database(tmp_path):
    w = DetectionWriter(tmp_path)
    car = Box3D(10.0, 0.0, 0.8, 4.0, 2.0, 1.6, 0.0, ObjectClass.CAR, 1.0)
    pts = np.array([[10, 0, 0.8, 1], [11.9, 0.9, 0.8, 0.5], [30, 0, 0, 1]], np.float32)
    w.write_frame(0, pts, [car])
    w.write_frame(1, pts, [])  # a frame without boxes must not crash
    for s in ("train", "val", "test"):
        w.write_split(s, [0, 1])
    _load("prepare_pcdet").main(["--data", str(tmp_path)])
    infos = pickle.loads((tmp_path / "custom_infos_train.pkl").read_bytes())
    assert [i["point_cloud"]["lidar_idx"] for i in infos] == ["000000", "000001"]
    assert infos[0]["annos"]["name"].tolist() == ["Car"] and infos[0]["annos"]["gt_boxes_lidar"].shape == (
        1,
        7,
    )
    assert infos[1]["annos"]["gt_boxes_lidar"].shape == (0, 7)
    assert (tmp_path / "custom_infos_test.pkl").exists()
    db = pickle.loads((tmp_path / "custom_dbinfos_train.pkl").read_bytes())
    assert db["Car"][0]["num_points_in_gt"] == 2
    got = np.fromfile(tmp_path / db["Car"][0]["path"], np.float32).reshape(-1, 4)
    np.testing.assert_allclose(got[:, :3], [[0, 0, 0], [1.9, 0.9, 0]], atol=1e-5)


def test_read_infos_num_features(tmp_path):
    w = DetectionWriter(tmp_path)
    w.write_frame(0, np.ones((3, 13), np.float32), [])
    w.write_split("train", [0])
    mod = _load("prepare_pcdet")
    assert mod.read_infos(tmp_path, "train", num_features=13)[0]["point_cloud"]["num_features"] == 13
    assert mod.read_infos(tmp_path, "train")[0]["point_cloud"]["num_features"] == 4


def test_gt_database_keeps_paint_columns(tmp_path):
    w = DetectionWriter(tmp_path)
    car = Box3D(10.0, 0.0, 0.8, 4.0, 2.0, 1.6, 0.0, ObjectClass.CAR, 1.0)
    pts = np.zeros((5, 13), np.float32)
    pts[:3] = [10, 0, 0.8, 1, *range(1, 9), 1]  # three points inside the car, two at the origin
    w.write_frame(0, pts, [car])
    w.write_split("train", [0])
    mod = _load("prepare_pcdet")
    db = mod.build_gt_database(tmp_path, mod.read_infos(tmp_path, "train", num_features=13))
    path = tmp_path / db["Car"][0]["path"]
    assert path.stat().st_size == 13 * 4 * 3
    np.testing.assert_allclose(np.fromfile(path, np.float32).reshape(-1, 13)[0, 4:], [*range(1, 9), 1])


def test_prepare_num_features_flag(tmp_path):
    w = DetectionWriter(tmp_path)
    w.write_frame(0, np.ones((3, 13), np.float32), [])
    for s in ("train", "val", "test"):
        w.write_split(s, [0])
    _load("prepare_pcdet").main(["--data", str(tmp_path), "--num-features", "13"])
    assert (
        pickle.loads((tmp_path / "custom_infos_val.pkl").read_bytes())[0]["point_cloud"]["num_features"] == 13
    )
