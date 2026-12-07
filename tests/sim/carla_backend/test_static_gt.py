import logging
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_av.sim.carla_backend.client import CarlaSimConfig
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.sim.carla_backend.static_gt import static_objects
from hybrid_av.types import ObjectClass
from hybrid_av.viz.evidence.record import EvidenceRecorder
from tests.sim.carla_backend.scenarios import straight_nominal


def _parked(fc, x=20.0, y=3.0, label="Car", i=7):
    """A static mesh at CARLA world (x, y), rotated 90 deg, in the fake world."""
    box = fc.BoundingBox(fc.Location(x, y, 0.8), fc.Vector3D(2.0, 1.0, 0.8), fc.Rotation(yaw=90.0))
    fc.last_world.env_objects.append((label, i, box))


def test_static_objects_are_world_frame_lib_objects_with_negative_ids(fake_carla):
    _parked(fake_carla)
    _parked(fake_carla, label="Bus", i=8)
    _parked(fake_carla, label="Bicycle", i=9)
    objs = static_objects(fake_carla.last_world)
    assert [(o.id, o.cls) for o in objs] == [
        (-8, ObjectClass.CAR),
        (-9, ObjectClass.TRUCK),
    ]  # the parked bicycle has no rider: not GT
    o = objs[0]
    assert (o.x, o.y, o.z) == pytest.approx((20.0, -3.0, 0.8))  # CARLA y is flipped
    assert o.yaw == pytest.approx(-np.pi / 2) and (o.length, o.width, o.height) == (4.0, 2.0, 1.6)
    assert (o.vx, o.vy) == (0.0, 0.0)


def test_missing_label_is_skipped_with_one_warning(fake_carla, caplog, monkeypatch):
    _parked(fake_carla)
    _parked(fake_carla, label="Bus", i=8)
    monkeypatch.delattr(fake_carla.CityObjectLabel, "Bus")
    with caplog.at_level(logging.WARNING):
        objs = static_objects(fake_carla.last_world)
    assert [o.cls for o in objs] == [ObjectClass.CAR]
    assert [r.getMessage() for r in caplog.records if "missing" in r.getMessage()] == [
        "CityObjectLabel.Bus missing: static Bus boxes skipped"
    ]


def test_evidence_pack_holds_actor_and_parked_car(fake_carla, tmp_path):
    _parked(fake_carla)
    sim = CarlaSim(CarlaSimConfig(sensors=None))
    try:
        obs = sim.reset(straight_nominal())
        car = fake_carla.last_world.spawn_actor(
            fake_carla.ActorBlueprint("vehicle.audi.tt"),
            fake_carla.Transform(fake_carla.Location(obs.ego.x + 10.0, 0.0, 0.0)),
        )
        truth = [sim._object(car)]
        assert [o.id for o in sim.static_gt] == [-8]
        rec = EvidenceRecorder(tmp_path / "ev", sim, dt=0.05, record_every=1)
        ego = SimpleNamespace(x=obs.ego.x, y=obs.ego.y, psi=0.0, vx=0.0, vy=0.0, t=0.0)
        out = SimpleNamespace(
            control=SimpleNamespace(ax=0.0),
            command=SimpleNamespace(steer=0.0, throttle=0.0, brake=0.0),
            mpc=SimpleNamespace(predicted=np.zeros((3, 5))),
            trajectory=None,
        )
        rec.on_tick(0, SimpleNamespace(ego=ego), truth, out)
        rec.writer._flush()
    finally:
        sim.close()
    a = np.load(next((tmp_path / "ev/raw").glob("shard_*.npz")))["actors@0"]
    assert a.shape == (2, 11)
    assert sorted(a[:, 0]) == [-8, car.id]
    parked = a[a[:, 0] == -8][0]  # ego frame: ahead of the ego by x - ego.x, 3 m to the right (lib y = -3)
    assert parked[2:5] == pytest.approx([20.0 - obs.ego.x, -3.0 - obs.ego.y, 0.8])
