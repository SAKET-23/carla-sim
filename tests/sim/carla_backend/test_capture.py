"""Capture mode: slam_capture rig schema, physics sub-stepping, per-world-frame sensor lists (A8)."""

from pathlib import Path

import pytest

from hybrid_av.sim.carla_backend.client import CarlaSimConfig
from hybrid_av.sim.carla_backend.sensors import load_rig, rig_world_dt
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.types import ActuatorCommand
from tests.sim.carla_backend.scenarios import straight_nominal

RIG = Path(__file__).resolve().parents[3] / "configs/sensors/slam_capture.yaml"
IDLE = ActuatorCommand(0.0, 0.0, 0.0)


def _specs():
    return {s.id: s for s in load_rig(RIG)}


def test_capture_rig_schema():
    specs = _specs()
    assert rig_world_dt(RIG) == 0.005
    lid = specs["lidar"].attributes
    assert lid["rotation_frequency"] == "20" and lid["sensor_tick"] == "0.0"
    assert specs["imu"].attributes["sensor_tick"] == "0.0"
    assert specs["gnss"].attributes["sensor_tick"] == "0.1"
    cams = [s for s in specs.values() if s.blueprint.startswith("sensor.camera")]
    assert {c.id for c in cams} == {"camera_front", "camera_front_right", "camera_front_depth"}
    assert all(c.attributes["sensor_tick"] == "0.05" for c in cams)
    assert "lidar_semantic" in specs and not any("radar" in k for k in specs)
    assert "camera_front_instance" not in specs


def test_capture_lidar_sensor_tick_zero():
    for sid in ("lidar", "lidar_semantic"):
        assert float(_specs()[sid].attributes["sensor_tick"]) == 0.0


@pytest.mark.parametrize(("world_dt", "n"), [(0.005, 10), (0.01, 5)])
def test_world_dt_substeps_ten_ticks_per_step(fake_carla, world_dt, n):
    sim = CarlaSim(CarlaSimConfig(sensors=None, world_dt=world_dt))
    try:
        sim.reset(straight_nominal())
        w, calls = fake_carla.last_world, []
        real = w.tick
        w.tick = lambda *a: (calls.append(1), real(*a))[1]
        sim.step(IDLE)
        assert len(calls) == n and sim.dt == 0.05
        assert w.settings.fixed_delta_seconds == world_dt
    finally:
        sim.close()


def test_capture_step_returns_per_frame_lists(fake_carla):
    sim = CarlaSim(CarlaSimConfig(sensors=RIG, world_dt=0.005))
    try:
        sim.reset(straight_nominal())
        sim.step(IDLE)
        d = sim.last_sensor_data
        for k in ("lidar", "lidar_semantic", "imu"):
            assert [x.frame for x in d[k]] == list(range(sim.last_frame - 9, sim.last_frame + 1))
        assert d["camera_front"].frame > sim.last_frame - 10 and not isinstance(d["camera_front"], list)
    finally:
        sim.close()
