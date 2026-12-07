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


def _far_then_near_navigation(monkeypatch, fake_carla, n_far):
    """The first `n_far` navmesh queries (initial spawns and targets) land 100 m away; later ones (ring candidates) are near."""
    world_cls = type(fake_carla.FakeWorld())
    orig, calls = world_cls.get_random_location_from_navigation, []

    def nav(self):
        calls.append(1)
        loc = orig(self)
        return fake_carla.Location(100.0 + loc.x, 0.0, 0.0) if len(calls) <= n_far else loc

    monkeypatch.setattr(world_cls, "get_random_location_from_navigation", nav)


def test_detection_script_respawns_walkers(fake_carla, tmp_path, monkeypatch):
    gen = _load("gen_detection_dataset")
    _far_then_near_navigation(monkeypatch, fake_carla, 10)  # 5 walkers: 5 spawns + 5 targets
    monkeypatch.setattr(
        type(fake_carla.FakeWorld().get_map()), "get_spawn_points", lambda self: [fake_carla.Transform()] * 3
    )  # the ego starts at the origin
    from hybrid_av.sim.carla_backend.traffic import Collector

    after, orig = [], Collector.refresh_walkers

    def spy(self, *args, **kw):
        before = list(self.walker_pairs)
        r = orig(self, *args, **kw)
        gone = {
            a.id for w, c in before for a in (w, c) if a.destroyed
        }  # flags now: the session destroys all on exit
        after.append(
            (
                before,
                list(self.walker_pairs),
                list(self.session.actors),
                gone,
                [a.id for a in self.session.actors if a.destroyed],
                [c.running for _, c in self.walker_pairs],
            )
        )
        return r

    monkeypatch.setattr(Collector, "refresh_walkers", spy)
    gen.main(["--towns", "Town03_Opt", "--frames-per-town", "3", "--split", "train", "--out", str(tmp_path),
              "--stride", "2", "--warmup", "0", "--vehicles", "0", "--walkers", "5", "--cyclists", "0"])  # fmt: skip
    world = fake_carla.last_world
    spawned = world.try_spawn_poses
    assert len(spawned) == 10  # 5 initial, then the 5 replacements after the first saved frame
    for t in spawned[5:]:
        assert 8 <= np.hypot(t.location.x, t.location.y) <= 45  # ego stays at the origin
    before, now, actors, gone, destroyed_in_session, running = after[
        0
    ]  # the first refresh moved all five far walkers
    assert gone == {a.id for w, c in before for a in (w, c)} and not destroyed_in_session
    assert len(now) == 5 and all(running) and all(c.attach_to is w for w, c in now)
    assert all(w in actors and c in actors for w, c in now) and not set(before) & set(now)
    assert all(w.transform.location.x < 100 for w, _ in now)
    assert after[1][0] == after[1][1]  # nothing far the second time


def test_detection_script_flags_default():
    a = (
        _load("gen_detection_dataset")
        .parser()
        .parse_args(["--towns", "Town01", "--frames-per-town", "1", "--split", "train", "--out", "x"])
    )
    assert (a.walkers, a.cyclists, a.walker_radius, a.images, a.vis_rule) == (50, 6, "8,45", False, False)


def test_images_flag_turns_rendering_on(fake_carla, tmp_path, monkeypatch):
    gen = _load("gen_detection_dataset")
    seen, orig = [], gen.carla_session
    monkeypatch.setattr(gen, "carla_session", lambda cfg: seen.append(cfg.no_rendering) or orig(cfg))
    _run_det(gen, tmp_path / "a", "Town01", "train")
    _run_det(gen, tmp_path / "b", "Town01", "train", ["--images"])
    assert seen == [True, False]


def test_vis_rule_refused_until_instance_ids(fake_carla, tmp_path):
    with pytest.raises(SystemExit) as e:
        _run_det(_load("gen_detection_dataset"), tmp_path, "Town01", "train", ["--vis-rule"])
    assert e.value.code == 2


def test_seg_script_uses_weather_schedule(fake_carla, tmp_path, monkeypatch):
    import yaml

    from hybrid_av.sim.carla_backend.weather import weather_schedule

    cfg = yaml.safe_load((_SCRIPTS.parent / "configs/perception/dataset_regen.yaml").read_text())
    cfg["episode_frames"] = 2
    (tmp_path / "regen.yaml").write_text(yaml.safe_dump(cfg))
    seen = []
    monkeypatch.setattr(type(fake_carla.FakeWorld()), "set_weather", lambda self, w: seen.append(vars(w)))
    q = tmp_path / "logs"
    q.mkdir()
    (q / "carla-2000.quality").write_text("Low\n")
    _load("gen_seg_dataset").main(
        ["--towns", "Town01", "--frames-per-town", "5", "--split", "train", "--out", str(tmp_path / "seg"),
         "--quality", "Low", "--quality-dir", str(q), "--stride", "2", "--warmup", "0", "--vehicles", "0",
         "--walkers", "1", "--regen-config", str(tmp_path / "regen.yaml")]
    )  # fmt: skip
    assert seen == weather_schedule(3, 0, cfg["weather"])  # 5 frames in 2-frame episodes: 3 episodes


def test_saved_frame_labels_use_snapshot_walkers(fake_carla):
    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    snap_before = world.get_snapshot()
    walker = world.spawn_actor(
        fake_carla.ActorBlueprint("walker.pedestrian.0001"),
        fake_carla.Transform(fake_carla.Location(10.0, 0.0, 0.0)),
    )
    walker.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0), fake_carla.Vector3D(0.3, 0.3, 0.9)
    )
    pts = np.tile([10.0, 0.0, 0.0, 1.0], (12, 1)).astype(np.float32)
    assert gen.label_boxes(world, ego, snap_before, pts) == []
    world.tick()
    assert len(gen.label_boxes(world, ego, world.get_snapshot(), pts)) == 1


def test_detection_script_images_writes_channels(fake_carla, tmp_path):
    import json

    _run_det(_load("gen_detection_dataset"), tmp_path, "Town03_Opt", "train", ["--images"])
    for d, ext in (("images/left", "png"), ("images/right", "jpg"), ("depth", "npy"), ("instance", "png"),
                   ("semantic", "png"), ("calib", "json")):  # fmt: skip
        assert len(list((tmp_path / d).glob(f"*.{ext}"))) == 2, d
    calib = json.loads((tmp_path / "calib/000000.json").read_text())
    assert calib["K"][0][0] == pytest.approx(640.0) and calib["baseline"] == pytest.approx(0.54)
    assert set(calib["weather"]) >= {"sun_altitude_angle", "fog_density"} and "speeds" in calib
    T = np.array(calib["T_cam_base"])
    np.testing.assert_allclose(
        T @ [11.5, 0.0, 1.6, 1.0], [0.0, 0.0, 10.0, 1.0], atol=1e-9
    )  # 10 m ahead of the camera


def test_detection_summary_reports_pedestrian_labels(fake_carla, tmp_path, capsys):
    _run_det(_load("gen_detection_dataset"), tmp_path, "Town01", "train")
    cap = capsys.readouterr()
    assert "Town01 labels (boxes/frames):" in cap.out
    assert "0 pedestrian labels" in cap.err  # the fake LiDAR has no points on walkers


def test_label_boxes_include_parked_cars_with_the_same_rules(fake_carla):
    from collections import Counter

    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    near = world.spawn_actor(
        fake_carla.ActorBlueprint("vehicle.audi.tt"),
        fake_carla.Transform(fake_carla.Location(10.0, 0.0, 0.0)),
    )
    near.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0.75), fake_carla.Vector3D(2.0, 1.0, 0.75)
    )
    box = lambda x, y: fake_carla.BoundingBox(
        fake_carla.Location(x, y, 0.75), fake_carla.Vector3D(2.0, 1.0, 0.75), fake_carla.Rotation(yaw=90.0)
    )
    world.env_objects += [("Car", 5, box(20.0, 3.0)), ("Car", 6, box(30.0, 3.0))]  # the second has no points
    pts = np.array([[10.0, 0.0, 0.75, 1.0]] * 12 + [[20.0, -3.0, 0.75, 1.0]] * 12, np.float32)
    counts = Counter()
    from hybrid_av.sim.carla_backend.static_gt import static_vehicle_boxes

    boxes = gen.label_boxes(
        world, ego, world.get_snapshot(), pts, static=static_vehicle_boxes(world), counts=counts
    )
    assert [b.cls for b in boxes] == [ObjectClass.CAR, ObjectClass.CAR]
    assert (boxes[1].x, boxes[1].y, boxes[1].z) == pytest.approx((20.0, -3.0, 0.75))  # base_link, y flipped
    assert boxes[1].yaw == pytest.approx(-np.pi / 2) and boxes[1].length == pytest.approx(4.0)
    assert counts == {"dynamic": 1, "static": 1}


@pytest.mark.parametrize(
    "actor, n_pts, kept",
    [
        ("walker.pedestrian.0001", 6, True),
        ("walker.pedestrian.0001", 4, False),
        ("vehicle.audi.tt", 6, False),
    ],
)
def test_min_points_is_per_class_and_reported(fake_carla, actor, n_pts, kept):
    from collections import Counter

    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    a = world.spawn_actor(
        fake_carla.ActorBlueprint(actor), fake_carla.Transform(fake_carla.Location(10.0, 0.0, 0.0))
    )
    a.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0.75), fake_carla.Vector3D(0.5, 0.5, 0.75)
    )
    world.spawn_actor(
        fake_carla.ActorBlueprint(actor), fake_carla.Transform(fake_carla.Location(90.0, 0.0, 0.0))
    )
    pts = np.tile([10.0, 0.0, 0.75, 1.0], (n_pts, 1)).astype(np.float32)
    drops = Counter()
    boxes = gen.label_boxes(world, ego, world.get_snapshot(), pts, drops=drops)
    cls = "PEDESTRIAN" if actor.startswith("walker") else "CAR"
    assert len(boxes) == kept
    assert drops == {(f"kept:{cls}" if kept else f"points:{cls}"): 1, f"range:{cls}": 1}


def test_points_floor_beats_a_lower_class_minimum(fake_carla, monkeypatch):
    gen = _load("gen_detection_dataset")
    monkeypatch.setitem(gen.MIN_POINTS, ObjectClass.PEDESTRIAN, 1)
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    w = world.spawn_actor(
        fake_carla.ActorBlueprint("walker.pedestrian.0001"),
        fake_carla.Transform(fake_carla.Location(10.0, 0.0, 0.0)),
    )
    w.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0.75), fake_carla.Vector3D(0.5, 0.5, 0.75)
    )
    pts = np.tile([10.0, 0.0, 0.75, 1.0], (2, 1)).astype(np.float32)
    assert gen.label_boxes(world, ego, world.get_snapshot(), pts) == []


def test_walker_with_body_points_counts_them(fake_carla):
    """The count logic is not what drops pedestrians: a walker (box centre 0.9 m up) with LiDAR points on its body keeps 5+."""
    gen = _load("gen_detection_dataset")
    world = fake_carla.last_world
    ego = world.spawn_actor(fake_carla.ActorBlueprint("vehicle.tesla.model3"), fake_carla.Transform())
    walker = world.spawn_actor(
        fake_carla.ActorBlueprint("walker.pedestrian.0001"),
        fake_carla.Transform(fake_carla.Location(20.0, 5.0, 0.0)),
    )
    walker.bounding_box = fake_carla.BoundingBox(
        fake_carla.Location(0, 0, 0.9), fake_carla.Vector3D(0.2, 0.2, 0.9)
    )
    world.tick()
    pts = np.array(
        [[20.0, -5.0, z, 1.0] for z in (0.2, 0.6, 1.0, 1.4, 1.7)], np.float32
    )  # lib y is left-positive
    drops = __import__("collections").Counter()
    boxes = gen.label_boxes(world, ego, world.get_snapshot(), pts, drops=drops)
    assert [b.cls for b in boxes] == [ObjectClass.PEDESTRIAN] and drops["kept:PEDESTRIAN"] == 1
