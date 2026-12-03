import math

import numpy as np
import pytest
from hybrid_av_nodes.bridge_core import camera_info
from scipy.ndimage import gaussian_filter, map_coordinates

from hybrid_av.sensors.calibration import (
    EPIPOLAR_FLAG_PX,
    Pinhole,
    epipolar_row_error,
    pose_matrix,
    project,
    transform,
    unproject,
)


def test_project_unproject_roundtrip():
    cam = Pinhole.from_fov(960, 540, 90.0)
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-5, 5, 50), rng.uniform(-3, 3, 50), rng.uniform(2, 40, 50)]
    uv, valid = project(pts, cam)
    assert valid.sum() > 10
    back = unproject(uv, pts[:, 2], cam)
    np.testing.assert_allclose(back, pts, atol=1e-6)


def test_center_ray_is_optical_axis():
    cam = Pinhole.from_fov(1280, 720, 90.0)
    p = unproject(np.array([[cam.cx, cam.cy]]), np.array([7.0]), cam)
    np.testing.assert_allclose(p, [[0.0, 0.0, 7.0]], atol=1e-12)
    uv, valid = project(np.array([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0], [100.0, 0.0, 1.0]]), cam)
    assert valid.tolist() == [True, False, False]
    np.testing.assert_allclose(uv[0], [cam.cx, cam.cy])


def test_fov90_focal_length():
    cam = Pinhole.from_fov(1280, 720, 90.0)
    assert cam.fx == pytest.approx(640.0) and cam.fy == cam.fx
    assert cam.fx == pytest.approx(camera_info(1280, 720, 90)["k"][0])


def test_pose_matrix_yaw_90():
    T = pose_matrix(1.0, 2.0, 3.0, 0.0, 0.0, math.pi / 2)
    np.testing.assert_allclose(transform(np.array([[1.0, 0.0, 0.0]]), T), [[1.0, 3.0, 3.0]], atol=1e-12)
    assert T.shape == (4, 4)


def _pair(yaw_deg, w=960, h=540, f=480.0, disp=20):
    rng = np.random.default_rng(3)
    tex = gaussian_filter(rng.normal(size=(h, w + 200)), 1.5)
    v, u = np.mgrid[0:h, 0:w].astype(float)
    left = map_coordinates(tex, [v, u + 100], order=3)
    theta = math.radians(yaw_deg)
    dv = (u - w / 2) * (v - h / 2) * theta / f  # vertical shift of a yaw error
    right = map_coordinates(tex, [v + dv, u + 100 + disp], order=3)
    return left, right


def test_epipolar_check_flags_yaw_error():
    assert epipolar_row_error(*_pair(0.0)) < 0.1
    assert epipolar_row_error(*_pair(0.5)) > EPIPOLAR_FLAG_PX
    assert epipolar_row_error(*_pair(0.3)) > EPIPOLAR_FLAG_PX
