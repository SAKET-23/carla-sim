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
