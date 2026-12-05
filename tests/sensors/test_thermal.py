import dataclasses
from pathlib import Path

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.sensors.thermal import (
    ThermalConfig,
    class_id_from_instance,
    render_lwir,
    temperature_image,
)

CFG = load_dataclass(ThermalConfig, Path(__file__).resolve().parents[2] / "configs/sensors/thermal.yaml")
H, W = 360, 640
ROAD, PED, CAR = 1, 12, 14  # CARLA tags: Roads, Pedestrian, Car


def scene(tag_blob, box=(100, 200, 200, 300)):
    tag = np.full((H, W), ROAD, np.uint8)
    inst = np.zeros((H, W), np.uint16)
    r0, r1, c0, c1 = box
    tag[r0:r1, c0:c1] = tag_blob
    inst[r0:r1, c0:c1] = 7
    return tag, inst, (slice(r0, r1), slice(c0, c1))


def test_config_fields_are_exactly_the_yaml_keys():
    assert CFG.size == (640, 360) and CFG.ambient_k == 288.0
    assert len(dataclasses.fields(ThermalConfig)) == 12


def test_class_id_from_instance_decodes():
    img = np.zeros((2, 2, 4), np.uint8)
    img[0, 0] = (1, 2, 12, 255)
    tag, inst = class_id_from_instance(img)
    assert tag[0, 0] == 12 and tag.dtype == np.uint8
    assert inst[0, 0] == 258 and inst.dtype == np.uint16


def test_thermal_pedestrian_warmer_than_road_at_night():
    tag, inst, m = scene(PED)
    out = render_lwir(temperature_image(tag, inst, {}, -20.0, CFG), 0.0, CFG, np.random.default_rng(0))
    road = np.ones((H, W), bool)
    road[m] = False
    road[80:220, 180:320] = False  # keep away from the blurred edge
    assert out[100:200, 200:300].mean() - out[road].mean() >= CFG.min_night_contrast * 65535


def test_thermal_sun_loaded_road_matches_pedestrian_at_day():
    tag, inst, m = scene(PED)
    t = temperature_image(tag, inst, {}, 70.0, CFG)
    assert abs(t[m].mean() - t[0, 0]) < 5.0


def test_thermal_moving_vehicle_has_warm_lower_third():
    tag, inst, m = scene(CAR, (100, 190, 200, 300))
    moving = temperature_image(tag, inst, {7: 8.0}, -20.0, CFG)
    lower, upper = moving[160:190, 200:300].mean(), moving[100:160, 200:300].mean()
    assert abs((lower - upper) - 30.0) < 1.0
    parked = temperature_image(tag, inst, {7: 0.0}, -20.0, CFG)
    assert np.ptp(parked[m]) == 0.0


def test_thermal_fog_attenuation_small():
    tag, inst, _ = scene(PED)
    t = temperature_image(tag, inst, {}, -20.0, CFG)
    s0 = render_lwir(t, 0.0, CFG, np.random.default_rng(0)).astype(float).std()
    s1 = render_lwir(t, 1.0, CFG, np.random.default_rng(0)).astype(float).std()
    assert 0.0 < (s0 - s1) / s0 < 0.2


def test_render_lwir_shape_and_dtype():
    t = np.full((H, W), 290.0, np.float32)
    a = render_lwir(t, 0.0, CFG, np.random.default_rng(3))
    b = render_lwir(t, 0.0, CFG, np.random.default_rng(3))
    assert a.shape == (360, 640) and a.dtype == np.uint16
    assert np.array_equal(a, b)
    assert not np.array_equal(a, render_lwir(t, 0.0, CFG, np.random.default_rng(4)))
