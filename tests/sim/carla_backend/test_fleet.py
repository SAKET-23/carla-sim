import math

import pytest

from hybrid_av.sim.carla_backend.client import CarlaSimConfig
from hybrid_av.sim.carla_backend.fleet import parse_spawns
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.types import ActuatorCommand
from tests.sim.carla_backend.scenarios import straight_nominal

_open: list[CarlaSim] = []


@pytest.fixture(autouse=True)
def _close_sims(fake_carla):
    yield
    while _open:
        _open.pop().close()


def _sim(**kw):
    sim = CarlaSim(CarlaSimConfig(sensors=None, **kw))
    _open.append(sim)
    return sim


def _fleet_vehicles(fake_carla, sim):
    return [
        a
        for a in fake_carla.last_world.actors.values()
        if a.type_id.startswith("vehicle.") and a is not sim.ego and getattr(a, "autopilot", False)
    ]


def test_parse_spawns():
    assert parse_spawns("") == []
    assert parse_spawns("1,2,0.5; 3,4,-1") == [(1.0, 2.0, 0.5), (3.0, 4.0, -1.0)]
    with pytest.raises(ValueError):
        parse_spawns("1,2")


def test_fleet_collects_n_vehicles(fake_carla):
    sim = _sim(n_fleet=2)
    sim.reset(straight_nominal())
    sim.step(ActuatorCommand(0, 0, 0))
    assert len(_fleet_vehicles(fake_carla, sim)) == 2
    assert set(sim.last_fleet) == {0, 1}
    lidar, pose = sim.last_fleet[0]
    assert lidar is not None and len(pose) == 3
    lidars = [a for a in fake_carla.last_world.actors.values() if a.type_id == "sensor.lidar.ray_cast"]
    assert len(lidars) == 2 and all(a.attributes["channels"] == "32" for a in lidars)


def test_fleet_spawns_param_places_vehicles(fake_carla):
    sim = _sim(n_fleet=2, fleet_spawns=((10.0, 5.0, 0.5), (30.0, -4.0, 0.0)))
    sim.reset(straight_nominal())
    placed = sorted(
        (v.transform.location.x, v.transform.location.y) for v in _fleet_vehicles(fake_carla, sim)
    )
    assert placed == [(10.0, -5.0), (30.0, 4.0)]  # library y is CARLA -y
    yaws = sorted(v.transform.rotation.yaw for v in _fleet_vehicles(fake_carla, sim))
    assert yaws == pytest.approx(sorted([-math.degrees(0.5), 0.0]))


def test_fleet_zero_adds_nothing(fake_carla):
    sim = _sim()
    sim.reset(straight_nominal())
    sim.step(ActuatorCommand(0, 0, 0))
    assert _fleet_vehicles(fake_carla, sim) == [] and sim.last_fleet == {}
    assert not [a for a in fake_carla.last_world.actors.values() if a.type_id == "sensor.lidar.ray_cast"]
