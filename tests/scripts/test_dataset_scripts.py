import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.perception.base import Box3D
from hybrid_av.types import ObjectClass

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_points_in_box_counts_rotated_box():
    gen = _load("gen_detection_dataset")
    b = Box3D(10.0, 0.0, 0.8, 4.0, 2.0, 1.6, 0.0, ObjectClass.CAR, 1.0)
    pts = np.array([[10, 0, 0.8, 1], [11.9, 0.9, 0.8, 1], [12.1, 0, 0.8, 1], [10, 0, 2.0, 1]], np.float32)
    assert gen.points_in_box(pts, b) == 2
    turned = Box3D(10.0, 0.0, 0.8, 4.0, 2.0, 1.6, np.pi / 2, ObjectClass.CAR, 1.0)  # long side along y
    assert gen.points_in_box(np.array([[10, 1.9, 0.8, 1], [11.9, 0, 0.8, 1]], np.float32), turned) == 1


def test_label_boxes_need_points_and_range(fake_carla):
    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    near = world.spawn_actor(
        fake_carla.ActorBlueprint("vehicle.audi.tt"),
        fake_carla.Transform(fake_carla.Location(10.0, 0.0, 0.0)),
    )
    world.spawn_actor(
        fake_carla.ActorBlueprint("walker.pedestrian.0001"),
        fake_carla.Transform(fake_carla.Location(30.0, 0.0, 0.0)),
    )
    near.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0.75), fake_carla.Vector3D(2.0, 1.0, 0.75)
    )
    pts = np.tile([10.0, 0.0, 0.75, 1.0], (12, 1)).astype(
        np.float32
    )  # 12 points in the car, none in the walker
    boxes = gen.label_boxes(world, ego, world.get_snapshot(), pts)
    assert [b.cls for b in boxes] == [ObjectClass.CAR]
    assert boxes[0].x == pytest.approx(10.0) and boxes[0].length == pytest.approx(4.0)


def test_detection_script_layout(fake_carla, tmp_path):
    _load("gen_detection_dataset").main(
        ["--towns", "Town03_Opt", "--frames-per-town", "2", "--split", "train", "--out", str(tmp_path),
         "--stride", "10", "--warmup", "0", "--vehicles", "3", "--walkers", "2", "--render-check", "1"]
    )  # fmt: skip
    assert len(list((tmp_path / "points").glob("*.npy"))) == 2
    assert len(list((tmp_path / "labels").glob("*.txt"))) == 2
    assert (tmp_path / "ImageSets/train.txt").read_text().split() == ["000000", "000001"]
    assert len(list((tmp_path / "render_check").glob("*.png"))) == 1
    assert not fake_carla.last_world.get_settings().synchronous_mode  # restored


def test_detection_script_appends_val_split(fake_carla, tmp_path):
    gen = _load("gen_detection_dataset")
    base = ["--stride", "10", "--warmup", "0", "--vehicles", "1", "--walkers", "0", "--out", str(tmp_path)]
    gen.main(["--towns", "Town03_Opt", "--frames-per-town", "1", "--split", "train", *base])
    gen.main(["--towns", "Town02", "--frames-per-town", "1", "--split", "val", *base])
    assert (tmp_path / "ImageSets/val.txt").read_text().split() == ["000001"]


def test_seg_script_layout(fake_carla, tmp_path):
    q = tmp_path / "logs"
    q.mkdir()
    (q / "carla-2000.quality").write_text("Low\n")
    _load("gen_seg_dataset").main(
        ["--towns", "Town03_Opt", "--frames-per-town", "2", "--split", "train", "--out", str(tmp_path / "seg"),
         "--quality", "Low", "--quality-dir", str(q), "--stride", "10", "--warmup", "0", "--vehicles", "2", "--walkers", "1"]
    )  # fmt: skip
    assert len(list((tmp_path / "seg/images").glob("*.png"))) == 2
    assert len(list((tmp_path / "seg/labels").glob("*.png"))) == 2
    assert not fake_carla.last_world.get_settings().synchronous_mode


@pytest.mark.parametrize("content", ["Epic\n", None])
def test_seg_script_refuses_quality_mismatch(fake_carla, tmp_path, content):
    if content:
        (tmp_path / "carla-2000.quality").write_text(content)
    with pytest.raises(SystemExit) as e:
        _load("gen_seg_dataset").main(
            ["--towns", "Town03_Opt", "--frames-per-town", "1", "--split", "train", "--out", str(tmp_path / "seg"),
             "--quality", "Low", "--quality-dir", str(tmp_path)]
        )  # fmt: skip
    assert e.value.code == 2
    assert fake_carla.load_world_calls == 0  # refused before touching the server


def test_traffic_is_destroyed_with_controllers_stopped(fake_carla, tmp_path):
    _load("gen_detection_dataset").main(
        ["--towns", "Town03_Opt", "--frames-per-town", "1", "--split", "train", "--out", str(tmp_path),
         "--warmup", "0", "--vehicles", "2", "--walkers", "2"]
    )  # fmt: skip
    assert not fake_carla.last_world.actors


def test_label_box_z_is_relative_to_ego_world_z(fake_carla):
    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(
        fake_carla.ActorBlueprint("vehicle.tesla.model3"),
        fake_carla.Transform(fake_carla.Location(0.0, 0.0, 5.0)),
    )
    near = world.spawn_actor(
        fake_carla.ActorBlueprint("vehicle.audi.tt"),
        fake_carla.Transform(fake_carla.Location(10.0, 0.0, 5.8)),
    )
    near.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0), fake_carla.Vector3D(2.0, 1.0, 0.75)
    )
    pts = np.tile([10.0, 0.0, 0.8, 1.0], (12, 1)).astype(np.float32)  # base_link z of the car centre
    boxes = gen.label_boxes(world, ego, world.get_snapshot(), pts)
    assert len(boxes) == 1 and boxes[0].z == pytest.approx(0.8)


def _run_det(gen, tmp_path, town, split, extra=()):
    gen.main(["--towns", town, "--frames-per-town", "2", "--split", split, "--out", str(tmp_path),
              "--stride", "2", "--warmup", "0", "--vehicles", "1", "--walkers", "1", *extra])  # fmt: skip


def test_detection_split_appends_and_meta(fake_carla, tmp_path):
    gen = _load("gen_detection_dataset")
    _run_det(gen, tmp_path, "Town01", "train")
    _run_det(gen, tmp_path, "Town03_Opt", "train")
    assert (tmp_path / "ImageSets/train.txt").read_text().split() == ["000000", "000001", "000002", "000003"]
    rows = (tmp_path / "meta.csv").read_text().split()
    assert rows[0] == "idx,town,split" and rows[1] == "0,Town01,train" and rows[-1] == "3,Town03_Opt,train"
    assert len(rows) == 5
    assert not fake_carla.last_world.get_settings().no_rendering_mode  # restored after the run


def test_detection_no_rendering_flag(fake_carla, tmp_path, monkeypatch):
    gen = _load("gen_detection_dataset")
    seen = []
    orig = gen.carla_session

    def spy(cfg):
        seen.append(cfg.no_rendering)
        return orig(cfg)

    monkeypatch.setattr(gen, "carla_session", spy)
    _run_det(gen, tmp_path, "Town01", "train")
    _run_det(gen, tmp_path, "Town01", "val", ["--no-no-rendering"])
    assert seen == [True, False]


def test_port_default_honours_env(monkeypatch):
    monkeypatch.setenv("CARLA_PORT", "2100")
    ports = []
    for name in ("gen_detection_dataset", "gen_seg_dataset"):
        ports.clear()
        mod = _load(name)
        monkeypatch.setattr(
            mod, "carla_session", lambda cfg: ports.append(cfg.port) or (_ for _ in ()).throw(KeyError)
        )
        monkeypatch.setattr(mod, "check_quality", lambda *a: None, raising=False)
        with pytest.raises(KeyError):
            mod.main(["--towns", "Town01", "--frames-per-town", "1", "--split", "train", "--out", "/tmp/_x_ds",
                      "--quality", "Low"] if name == "gen_seg_dataset" else
                     ["--towns", "Town01", "--frames-per-town", "1", "--split", "train", "--out", "/tmp/_x_ds"])  # fmt: skip
        assert ports == [2100]


def test_seg_appends_hist_meta_and_sensor_tick(fake_carla, tmp_path, capsys):
    q = tmp_path / "logs"
    q.mkdir()
    (q / "carla-2000.quality").write_text("Low\n")
    gen = _load("gen_seg_dataset")
    out = tmp_path / "seg"
    for town in ("Town01", "Town03_Opt"):
        gen.main(["--towns", town, "--frames-per-town", "2", "--split", "train", "--out", str(out),
                  "--quality", "Low", "--quality-dir", str(q), "--stride", "4", "--warmup", "0",
                  "--vehicles", "1", "--walkers", "0"])  # fmt: skip
    assert (out / "train.txt").read_text().split() == ["000000", "000001", "000002", "000003"]
    import json

    hist = json.loads((out / "hist_train.json").read_text())
    assert sum(hist.values()) == 4 * 8  # 4 frames of 4x2 px
    assert (out / "meta.csv").read_text().split()[-1] == "3,Town03_Opt,train"
    assert "tags" in capsys.readouterr().out


def test_seg_phase_offset_cameras_save_without_blocking(fake_carla, tmp_path, monkeypatch):
    from hybrid_av.sim.carla_backend.sensors import SensorQueues

    def no_wait(*a, **k):
        raise AssertionError("seg collection must not block")

    monkeypatch.setattr(SensorQueues, "collect", no_wait)
    monkeypatch.setattr(type(fake_carla.FakeWorld()), "sensor_tick_phase", 3)
    q = tmp_path / "logs"
    q.mkdir()
    (q / "carla-2000.quality").write_text("Low\n")
    _load("gen_seg_dataset").main(
        ["--towns", "Town01", "--frames-per-town", "3", "--split", "train", "--out", str(tmp_path / "seg"),
         "--quality", "Low", "--quality-dir", str(q), "--stride", "4", "--warmup", "5", "--vehicles", "1", "--walkers", "0"]
    )  # fmt: skip
    assert len(list((tmp_path / "seg/images").glob("*.png"))) == 3


def test_seg_raises_when_cameras_never_fire(fake_carla, tmp_path, monkeypatch):
    monkeypatch.setattr(type(fake_carla.FakeWorld()), "sensor_tick_phase", 3)
    monkeypatch.setattr(
        type(fake_carla.FakeWorld()), "_fires", lambda self, sensor: "camera" not in sensor.type_id
    )
    q = tmp_path / "logs"
    q.mkdir()
    (q / "carla-2000.quality").write_text("Low\n")
    with pytest.raises(RuntimeError, match="camera not firing"):
        _load("gen_seg_dataset").main(
            ["--towns", "Town01", "--frames-per-town", "1", "--split", "train", "--out", str(tmp_path / "seg"),
             "--quality", "Low", "--quality-dir", str(q), "--stride", "2", "--warmup", "0", "--vehicles", "1", "--walkers", "0"]
        )  # fmt: skip
