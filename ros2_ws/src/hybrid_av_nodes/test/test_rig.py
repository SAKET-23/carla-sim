import math
from pathlib import Path

import numpy as np
import pytest
from hybrid_av_nodes.rig import lidar_to_base, load_rig

RIG = Path(__file__).parents[4] / "configs/sensors/carla_rig.yaml"


def test_rig_has_four_radars_and_sensor_frames():
    r = load_rig(RIG)
    assert {x.sensor_id for x in r.radars} == {"front", "rear", "left", "right"}
    rear = next(x for x in r.radars if x.sensor_id == "rear")
    assert rear.x == pytest.approx(-2.4) and abs(abs(rear.yaw) - math.pi) < 1e-9
    children = {c for _, c, _ in r.static_transforms}
    assert {"sensor_kit_link", "lidar_top", "camera_front", "camera_front_optical", "imu",
            "radar_front", "radar_rear", "radar_left", "radar_right"} <= children  # fmt: skip


def test_optical_frame_and_lidar_mount():
    r = load_rig(RIG)
    tf = {c: (p, xyzrpy) for p, c, xyzrpy in r.static_transforms}
    assert tf["camera_front_optical"][0] == "camera_front"
    assert tf["camera_front_optical"][1] == pytest.approx((0, 0, 0, -math.pi / 2, 0, -math.pi / 2))
    assert tf["lidar_top"] == ("sensor_kit_link", (0.0, 0.0, 1.9, 0.0, 0.0, 0.0))
    assert tf["sensor_kit_link"][0] == "base_link"


def test_lidar_to_base_applies_mount():
    out = lidar_to_base(np.array([[1.0, 0.0, 0.0, 0.5]], np.float32), (0.5, 0.0, 1.9, 0.0, 0.0, math.pi / 2))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.5, 1.0, 1.9, 0.5]], atol=1e-6)


V2 = Path(__file__).parents[4] / "configs/sensors/carla_rig_v2.yaml"


def test_static_tf_right_camera_frames():
    r = load_rig(V2)
    tf = {c: (p, xyzrpy) for p, c, xyzrpy in r.static_transforms}
    assert tf["camera_front_right"] == ("sensor_kit_link", (1.5, -0.54, 1.6, 0.0, 0.0, 0.0))
    assert tf["camera_front_right_optical"][0] == "camera_front_right"
    assert tf["camera_thermal"] == ("camera_front_optical", (0.0,) * 6) and "gnss" in tf
    assert len(r.static_transforms) == len(tf)  # one transform per frame
    cams = {c.id: c for c in r.cameras}
    assert cams["camera_front"].tx == 0.0 and cams["camera_front_right"].frame == "camera_front_right"
    assert cams["camera_front_right"].tx == pytest.approx(-640.0 * 0.54)  # fx = 640 at 1280 px, FOV 90


def test_rig_chain_places_point():
    from hybrid_av.sensors.calibration import Pinhole, pose_matrix, project, transform

    tf = {c: (p, xyzrpy) for p, c, xyzrpy in load_rig(V2).static_transforms}
    T = np.eye(4)
    for frame in ("camera_front_optical", "camera_front", "sensor_kit_link"):  # base_link <- ... <- optical
        pose = tf[frame][1]
        T = pose_matrix(*pose) @ T
    # T maps optical -> sensor_kit_link (= base_link); a point 10 m ahead at camera height
    p = transform(np.array([[11.5, 0.0, 1.6]]), np.linalg.inv(T))
    uv, valid = project(p, Pinhole.from_fov(1280, 720, 90.0))
    assert valid[0] and np.abs(uv[0] - (640, 360)).max() < 0.5


def test_rig_pinhole_and_T_cam_base():
    r = load_rig(RIG)
    cam = r.pinhole("camera_front")
    assert cam.width > 0 and cam.cx == cam.width / 2 and cam.fx > 0
    T = r.T_cam_base("camera_front")
    mount = next(t for _, c, t in r.static_transforms if c == "camera_front")
    p_cam = (
        T[:3, :3] @ np.array([10.0, 0.0, mount[2]]) + T[:3, 3]
    )  # a point 10 m ahead, level with the camera
    assert (
        abs(p_cam[2] - (10.0 - mount[0])) < 1e-6 and abs(p_cam[0] + mount[1]) < 1e-6 and abs(p_cam[1]) < 1e-6
    )  # optical z forward
