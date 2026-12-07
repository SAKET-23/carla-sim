import math
from pathlib import Path

import yaml

from hybrid_av.sim.carla_backend.sensors import load_rig

CFG = Path(__file__).parents[2] / "configs/sensors"
V1, V2 = CFG / "carla_rig.yaml", CFG / "carla_rig_v2.yaml"
BLUEPRINTS = {
    "sensor.camera.rgb", "sensor.camera.depth", "sensor.camera.semantic_segmentation",
    "sensor.camera.instance_segmentation", "sensor.lidar.ray_cast", "sensor.lidar.ray_cast_semantic",
    "sensor.other.radar", "sensor.other.imu", "sensor.other.gnss",
}  # fmt: skip
GROUPS = {"base", "stereo", "labels", "nav", "radars", "dvs", "surround"}


def _by_id(path):
    return {s["id"]: s for s in yaml.safe_load(path.read_text())["sensors"]}


def test_rig_v2_schema():
    sensors = yaml.safe_load(V2.read_text())["sensors"]
    ids = [s["id"] for s in sensors]
    assert len(ids) == len(set(ids))
    for s in sensors:
        assert {"id", "frame", "blueprint", "mount", "attributes"} <= s.keys()
        assert s["blueprint"] in BLUEPRINTS, s["id"]
        assert s.get("group", "base") in GROUPS, s["id"]


def test_v1_ids_present_and_unchanged():
    v1, v2 = _by_id(V1), _by_id(V2)
    for i, s in v1.items():
        assert i in v2
        assert s["mount"] == v2[i]["mount"] and s["blueprint"] == v2[i]["blueprint"]
        assert s["attributes"].items() <= v2[i]["attributes"].items(), (
            i
        )  # the IMU only gains noise attributes


def test_right_camera_baseline_054():
    v2 = _by_id(V2)
    left, right = v2["camera_front"], v2["camera_front_right"]
    assert abs((right["mount"]["y"] - left["mount"]["y"]) + 0.54) < 1e-9
    for k in ("image_size_x", "image_size_y", "fov"):
        assert right["attributes"][k] == left["attributes"][k]


def test_groups_filter():
    assert {s.id for s in load_rig(V2, groups={"stereo"})} == {"camera_front_right", "camera_front_depth"}
    default = {s.id for s in load_rig(V2)}
    assert "lidar_semantic" not in default and "radar_rear" not in default
    assert {"lidar", "imu", "gnss", "radar_front_left"} <= default
    assert len(load_rig(V1)) == 8 and {s.id for s in load_rig(V1, groups={"base"})} == set(_by_id(V1))


def test_lidar_semantic_enabled_with_labels_group():
    s = _by_id(V2)["lidar_semantic"]
    assert (
        s["enabled"] is False
        and s["group"] == "labels"
        and s["blueprint"] == "sensor.lidar.ray_cast_semantic"
    )
    lidar = _by_id(V2)["lidar"]
    assert s["mount"] == lidar["mount"]
    assert not any("dropoff" in k or "noise" in k for k in s["attributes"])


def test_noise_block_has_source_url():
    n = yaml.safe_load(V2.read_text())["noise"]
    assert n["source"].startswith("https://")
    assert {"imu", "gnss"} <= n.keys()


def test_noise_numbers_have_provenance_comment():
    import re

    lines = V2.read_text().split("noise:\n", 1)[1].split("\nsensors:", 1)[0].splitlines()
    nums = [ln for ln in lines if re.match(r"\s+\w+:\s+-?[\d.]+(e-?\d+)?\s*(#|$)", ln)]
    assert len(nums) == 10
    for ln in nums:
        comment = ln.partition("#")[2]
        assert any(k in comment for k in ("http", "unverified", "chosen here")), ln


def test_surround_group_six_rgb_six_semantic_off_by_default():
    specs = load_rig(V2, groups={"surround"})
    assert len(specs) == 12
    rgb = {s.id: s for s in specs if s.blueprint == "sensor.camera.rgb"}
    sem = {s.id: s for s in specs if s.blueprint == "sensor.camera.semantic_segmentation"}
    assert sorted(rgb) == sorted(f"cam_{n}" for n in ("F", "FL", "FR", "R", "RL", "RR"))
    assert sorted(sem) == sorted(f"sem_{n}" for n in ("F", "FL", "FR", "R", "RL", "RR"))
    # library frame: yaw positive = left, so FL is +55 deg (the spec's -55 is CARLA's clockwise-positive yaw)
    yaws = {i[4:]: round(math.degrees(s.yaw)) for i, s in rgb.items()}
    assert yaws == {"F": 0, "FL": 55, "FR": -55, "R": 180, "RL": 125, "RR": -125}
    for s in specs:
        assert s.attributes["fov"] == "90" and (
            s.attributes["image_size_x"],
            s.attributes["image_size_y"],
        ) == ("800", "450")
    for i, s in sem.items():
        assert (s.x, s.y, s.z, s.yaw) == (
            rgb["cam_" + i[4:]].x,
            rgb["cam_" + i[4:]].y,
            rgb["cam_" + i[4:]].z,
            rgb["cam_" + i[4:]].yaw,
        )
    assert not {s.id for s in load_rig(V2)} & {s.id for s in specs}
