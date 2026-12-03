import pytest

from hybrid_av.sim.carla_backend.client import CarlaSimConfig, carla_session
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.sim.carla_backend.traffic import open_collector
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


def test_bg_traffic_spawn_counts(fake_carla):
    sim = _sim(n_bg_vehicles=20, n_bg_walkers=20)
    obs = sim.reset(straight_nominal())
    actors = fake_carla.last_world.actors.values()
    vehicles = {a.id for a in actors if a.type_id.startswith("vehicle.") and a is not sim.ego}
    walkers = {a.id for a in actors if a.type_id.startswith("walker.")}
    assert len(vehicles) == 20 and len(walkers) == 20
    assert {
        o.id for o in obs.objects
    } == vehicles | walkers  # ids equal actor ids; controllers are not objects
    assert {o.id for o in sim.step(ActuatorCommand(0, 0, 0))[0].objects} == vehicles | walkers


def test_no_bg_by_default(fake_carla):
    assert _sim().reset(straight_nominal()).objects == ()


def test_weather_preset_and_dict(fake_carla):
    _sim(weather="HardRainNoon").reset(straight_nominal())
    assert fake_carla.last_world.weather is fake_carla.WeatherParameters.HardRainNoon
    w = {"sun_altitude_angle": -30.0, "precipitation": 80.0}
    _sim(weather=w).reset(straight_nominal())
    assert fake_carla.last_world.weather.precipitation == 80.0
    with pytest.raises(ValueError, match="Nope"):
        _sim(weather="Nope").reset(straight_nominal())


def test_open_collector_unchanged_by_extraction(fake_carla):
    """Golden spawn order of the pre-extraction open_collector (seed 7: ego, 5 vehicles, 3 walkers)."""
    from pathlib import Path

    rig = Path(__file__).resolve().parents[3] / "configs/sensors/carla_rig.yaml"
    with carla_session(CarlaSimConfig()) as s:
        open_collector(s, rig, ["lidar"], 7, n_vehicles=5, n_walkers=3)
        world = fake_carla.last_world
        xs = [round(t.location.x) for t in world.try_spawn_poses][
            :5
        ]  # walker spots come from a global id counter
        kinds = [a.type_id for a in s.actors if a.type_id.startswith(("vehicle.", "walker."))]
    assert xs == GOLDEN_XS and kinds == GOLDEN_KINDS


GOLDEN_XS = [120, 450, 100, 400, 500]
GOLDEN_KINDS = [
    "vehicle.tesla.model3", "vehicle.diamondback.century", "vehicle.tesla.model3", "vehicle.tesla.model3",
    "vehicle.tesla.model3", "vehicle.audi.tt", *["walker.pedestrian.0001"] * 3,
]  # fmt: skip
