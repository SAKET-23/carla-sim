import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import render_slam_evidence as r

from hybrid_av.eval import ate


def test_projection_kitti_style_calib():
    # camera frame is x right, y down, z forward; lidar is x forward, y left, z up
    tr = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], float)
    p2 = np.array([[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], float)
    pts = np.array([[10, 0, 0], [10, 1, 0], [10, 0, 1], [-5, 0, 0], [10, 100, 0]], float)
    uv, depth, keep = r.project_lidar(pts, tr, p2, (376, 1241))
    assert keep.tolist() == [True, True, True, False, False]  # behind the camera / outside the image
    np.testing.assert_allclose(depth, [10, 10, 10])
    np.testing.assert_allclose(uv[0], [600, 180])
    assert uv[1, 0] < 600 and uv[2, 1] < 180  # lidar left -> image left, lidar up -> image up


def test_error_colour_green_to_red():
    c = r.error_color(np.array([0.0, 10.0, 1.25]), lo=0.5, hi=2.0)
    assert c[0, 1] > c[0, 0] and c[1, 0] > c[1, 1]  # low error green, high error red
    assert c.dtype == np.uint8 and c.shape == (3, 3)


def test_pair_errors_sync_and_running_ate_matches_metrics():
    t = np.arange(10) * 0.1
    gt = np.c_[t, np.arange(10.0), np.zeros(10), np.zeros(10), np.tile([0, 0, 0, 1.0], (10, 1))]
    est = gt.copy()
    est[:, 1] += 0.5 * np.arange(10) / 9  # drifting estimate
    est = est[1:]  # first scan has no estimate row
    idx, err = r.pair_errors(est, gt)
    assert len(idx) == 9
    run = r.running_ate(err)
    assert run[-1] == pytest.approx(ate.ate_rmse(est[:, 1:4], gt[1:, 1:4], align=False), abs=1e-12)
    assert run[0] == err[0]


def test_layouts_fill_1080p_without_overlap():
    for name, n in (("single", 1), ("compare", 2)):
        rects = r.layout(name, n)
        canvas = np.zeros((1080, 1920), int)
        for x, y, w, h in rects.values():
            canvas[y : y + h, x : x + w] += 1
        assert canvas.max() == 1 and canvas.min() == 1, name
    assert r.layout("single", 1)["view3d"][2:] == (1280, 720)
    assert r.layout("single", 1)["camera"][2:] == (640, 360)
    assert r.layout("single", 1)["strip"][2:] == (1280, 360)


def test_frame_plan_has_orbit_and_every_nth():
    plan = r.frame_plan(101, every=10, orbit_frames=5)
    assert [k for k, a in plan if a is None] == list(range(0, 101, 10))
    assert [k for k, a in plan if a is not None] == [100] * 5
    assert plan[-1][1] > plan[-2][1]  # the orbit angle advances


def test_carla_calib_puts_a_point_ahead_of_the_camera_mount_at_the_image_centre():
    import bag_to_slam_inputs as b

    tr = b.lidar_to_optical([0, 0, 1.9], [1.5, 0, 1.6])  # lidar 1.9 m up, camera 1.5 m ahead and 1.6 m up
    p2 = np.array([[640, 0, 640, 0], [0, 640, 360, 0], [0, 0, 1, 0]], float)
    pts = np.array([[11.5, 0, -0.3]])  # 10 m ahead of the camera, at its height (lidar frame)
    uv, depth, _ = r.project_lidar(pts, tr, p2, (720, 1280))
    np.testing.assert_allclose(uv[0], [640, 360], atol=1e-9)
    np.testing.assert_allclose(depth, [10.0])


def test_interp_poses_midpoint():
    import bag_to_slam_inputs as b

    q = Rotation.from_euler("z", [0, 90], degrees=True).as_quat()
    p, R = b.interp_poses(np.array([0.5]), np.array([0.0, 1.0]), np.array([[0, 0, 0], [2, 0, 0.0]]), q)
    np.testing.assert_allclose(p, [[1, 0, 0]])
    np.testing.assert_allclose(Rotation.from_matrix(R[0]).as_euler("zyx", degrees=True)[0], 45, atol=1e-9)
