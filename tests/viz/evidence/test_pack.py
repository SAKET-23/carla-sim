import json

import numpy as np

from hybrid_av.viz.evidence.metrics import perception_counts, seg_iou
from hybrid_av.viz.evidence.pack import EXPECTED, Pack
from tests.viz.evidence.synth import N, make_pack


def test_pack_layout_and_roundtrip(tmp_path):
    make_pack(tmp_path)
    for f in ("manifest.json", "frames.csv", "metrics.json", "metrics_per_tick.csv"):
        assert (tmp_path / f).is_file(), f
    assert sorted(p.name for p in (tmp_path / "raw").glob("shard_*.npz")) == ["shard_0000.npz"]
    assert (tmp_path / "raw/cam/camera_front/000000.jpg").is_file()
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["ticks"] == N and m["missing"] == [] and set(EXPECTED) <= set(m["streams"])
    p = Pack(tmp_path)
    assert p.ticks() == list(range(0, N, 2))
    assert p.get("lidar", 2).dtype == np.float16 and p.get("lidar", 3) is None
    assert p.get("mpc", 3).shape == (21, 2)  # per-tick stream is present on non-full ticks
    assert p.image("raw", "camera_front", 2).size == (128, 72)
    assert p.image("out", "cam_F", 2).shape == (45, 80)
    assert p.static("route_xy").shape == (101, 2)


def test_shards_of_100_ticks(tmp_path):
    make_pack(tmp_path, n=205)
    assert sorted(p.name for p in (tmp_path / "raw").glob("shard_*.npz")) == [
        f"shard_000{i}.npz" for i in range(3)
    ]
    assert Pack(tmp_path).get("ego", 204).shape[0] > 5


def test_absent_streams_listed_in_manifest_missing(tmp_path):
    make_pack(tmp_path, streams={"ego", "mpc", "actors"})
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert "lidar" in m["missing"] and "radar" in m["missing"] and "segmentation" in m["missing"]
    assert "ego" in m["streams"] and "ego" not in m["missing"]
    assert Pack(tmp_path).has("lidar") is False


def test_metrics_per_tick_columns(tmp_path):
    make_pack(tmp_path)
    p = Pack(tmp_path)
    assert np.allclose(p.metric("speed"), 15.0) and len(p.metric("tick")) == N
    assert np.isclose(p.metric("cross_track")[5], 0.5)
    assert {"tp", "fp", "fn", "ate", "driving_score"} <= set(p.columns)
    ms = json.loads((tmp_path / "metrics.json").read_text())
    assert np.isclose(ms["summary"]["cross_track_rmse"], np.sqrt(np.mean((0.1 * np.arange(N)) ** 2)))


def test_perception_counts_and_iou():
    gt = np.array([[0, 0, 10.0, 0, 0, 4, 2, 1.5, 0, 0, 0], [1, 3, 5.0, 3, 0, 1, 1, 1.7, 0, 0, 0]])
    det = np.array(
        [[10.2, 0, 0, 4, 2, 1.5, 0, 0.9, 0], [30.0, 0, 0, 4, 2, 1.5, 0, 0.8, 0]]
    )  # car hit, car FP, ped FN
    c = perception_counts(gt, det)
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1)
    assert (c["tp_Car"], c["fp_Car"], c["fn_Pedestrian"]) == (1, 1, 1)
    a = np.array([[0, 1], [1, 1]])
    assert np.isclose(seg_iou(a, np.array([[0, 1], [0, 1]]), 2)[1], 2 / 3)
    assert np.isnan(seg_iou(a, a, 3)[2])
