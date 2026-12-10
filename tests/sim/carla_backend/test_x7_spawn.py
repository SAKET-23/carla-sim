import math

import numpy as np
import pytest

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import FrictionZone, ScriptedActor
from hybrid_av.sim.carla_backend.client import CarlaSimConfig, carla_session
from hybrid_av.sim.carla_backend.scenario_setup import ActorDirector
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.types import ActuatorCommand, EgoState, ObjectClass
from tests.sim.carla_backend.scenarios import straight_nominal

EGO = EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0)
FAMILIES = (
    "occluded_pedestrian", "cut_in", "construction_bypass", "friction_drop", "sensor_failure",
    "gnss_denied_tunnel", "lead_hard_brake", "stopped_vehicle", "unprotected_left", "highway_merge",
    "night_fog",
)  # fmt: skip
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


def _director(scenario, route):
    session = carla_session(CarlaSimConfig()).__enter__()
    return ActorDirector(session.world, session.tm, scenario, route, np.random.default_rng(0), session.actors)


@pytest.mark.parametrize("family", FAMILIES)
def test_spawn_family(fake_carla, family):
    scn = make_scenario(family, 3)
    director = _director(scn, scn.route)
    spawned = director.spawn(EGO)
    for k in range(1, 40):  # cross / oncoming streams appear in tick
        director.tick(0.05 * k, 1.0 + 0.4 * k, EGO)
    assert director.skipped == [] and len(spawned) <= len(scn.actors)
    kinds = {a.kind for a in scn.actors}
    if "static_obstacle" in kinds:
        assert all(s.type_id == "static.prop.constructioncone" for s in spawned if "static" in s.type_id)
        assert any(s.type_id == "static.prop.constructioncone" for s in spawned)
    if kinds & {"cut_in", "idm_vehicle", "oncoming_stream"}:
        assert any(hasattr(a, "target_velocity") for a in director.actors)


def test_weather_preset_applied(fake_carla):
    _sim().reset(straight_nominal(weather="HardRainNoon"))
    assert fake_carla.last_world.weather is fake_carla.WeatherParameters.HardRainNoon
    _sim().reset(straight_nominal(weather="fog"))
    w = fake_carla.last_world.weather
    assert (w.fog_density, w.fog_distance) == (50.0, 10.0)
    _sim().reset(straight_nominal(weather="night_fog sun=-12.0 fog=65.0 base=cut_in"))
    w = fake_carla.last_world.weather
    assert (w.sun_altitude_angle, w.fog_density) == (-12.0, 65.0)
    _sim().reset(
        straight_nominal()
    )  # 'default': ClearNoon (the zero WeatherParameters puts the sun at the horizon)
    assert fake_carla.last_world.weather is fake_carla.WeatherParameters.ClearNoon


def test_weather_independent_of_friction(fake_carla):
    sim = _sim(tire_friction_scale=0.3)
    sim.reset(straight_nominal(weather="HardRainNoon", friction_zones=(FrictionZone(20.0, 40.0, 0.35),)))
    fake_carla.ego.transform.location.x = 30.0
    sim.step(ActuatorCommand(0.0, 0.0, 0.0))
    assert all(
        w.tire_friction == pytest.approx(3.5 * 0.3) for w in fake_carla.ego.get_physics_control().wheels
    )


def test_lead_braking_enforced_by_velocity(fake_carla):
    p = {"s0": 30.0, "v_cruise": 12.0, "brake_t": 1.0, "brake_to": 0.0, "brake_decel": 7.0}
    scn = straight_nominal(actors=(ScriptedActor(1, ObjectClass.CAR, "lead", p),))
    director = _director(scn, RouteBuilder.straight(300.0, 12.0))
    (lead,) = director.spawn(EGO)
    for k in range(1, 61):
        t = 0.05 * k
        director.tick(t, 0.0, EGO)
        if t > 1.0:
            expect = max(12.0 - 7.0 * (t - 1.0), 0.0)
            assert math.hypot(lead.target_velocity.x, lead.target_velocity.y) == pytest.approx(
                expect, abs=7.0 * 0.05 + 1e-9
            )


def test_unknown_blueprint_falls_back(fake_carla, monkeypatch):
    from tests.fakes import carla_fake

    orig = carla_fake.BlueprintLibrary.find

    def find(self, id):
        if id == "static.prop.constructioncone":
            raise IndexError(id)  # as the real library does
        return orig(self, id)

    monkeypatch.setattr(carla_fake.BlueprintLibrary, "find", find)
    scn = make_scenario("construction_bypass", 3)
    director = _director(scn, scn.route)
    with pytest.warns(UserWarning, match="constructioncone"):
        spawned = director.spawn(EGO)
    assert spawned and all(s.type_id.startswith("static.prop.") for s in spawned)
    assert all(s.type_id != "static.prop.constructioncone" for s in spawned)


@pytest.mark.parametrize("family", FAMILIES)
def test_observed_object_ids_are_scenario_ids(fake_carla, family):
    """Pass rules and metrics read act<scenario id>_x; CARLA's own actor ids must not leak into Observation.objects."""
    scn = make_scenario(family, 3)
    sim = _sim()
    sim.reset(straight_nominal(actors=scn.actors, junction_s=scn.junction_s))
    ids = {o.id for o in sim.step(ActuatorCommand(0, 0, 0))[0].objects}
    wanted = {a.id for a in scn.actors if a.kind not in ("cross_stream", "oncoming_stream")}
    assert wanted - set(sim._director.skipped) <= ids
