import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

from hybrid_av.perception.base import GtSegmenter
from hybrid_av.perception.classes import TRAIN_CLASSES
from hybrid_av.perception.painting import drop_paint, one_hot_scores, paint_points, paint_with_mode
from hybrid_av.sensors.calibration import Pinhole, pose_matrix, project, transform
from hybrid_av.sensors.sync import compensate_points

K = len(TRAIN_CLASSES)
ROAD, VEHICLE, PERSON = (TRAIN_CLASSES.index(c) for c in ("road", "vehicle", "person"))
W, H = 640, 360
CAM = Pinhole.from_fov(W, H, 90.0)  # fx = 320
OPTICAL = pose_matrix(
    0, 0, 0, -np.pi / 2, 0, -np.pi / 2
)  # body (x fwd) -> optical, as hybrid_av_nodes/rig.py
RIG = Path(__file__).resolve().parents[2] / "configs/sensors/carla_rig_v2.yaml"


def t_cam_base(dyaw=0.0, dy=0.0) -> np.ndarray:
    """base_link -> camera optical frame, from the rig v2 camera_front mount; optional extrinsic error."""
    m = next(s for s in yaml.safe_load(RIG.read_text())["sensors"] if s["id"] == "camera_front")["mount"]
    T_base_cam = pose_matrix(m["x"], m["y"] + dy, m["z"], 0, m.get("pitch", 0.0), m["yaw"] + dyaw) @ OPTICAL
    return np.linalg.inv(T_base_cam)


def hull_mask(corners_base, T, value, mask) -> np.ndarray:
    uv, _ = project(transform(corners_base, T), CAM)
    cv2.fillConvexPoly(mask, cv2.convexHull(uv.round().astype(np.int32)), int(value))
    return mask


def box_corners(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)


def box_surface_points(corners, n, rng):
    lo, hi = corners.min(0), corners.max(0)
    p = rng.uniform(lo, hi, (n, 3))
    ax = rng.integers(0, 3, n)  # snap one coordinate to a face
    p[np.arange(n), ax] = np.where(rng.random(n) < 0.5, lo[ax], hi[ax])
    return p


def with_i(p):
    return np.hstack([p, np.ones((len(p), 1))]).astype(np.float32)


def painted_class(out):
    return np.where(out[:, -1] > 0, out[:, 4 : 4 + K].argmax(1), -1)


def test_known_projection():
    # base (11.5, 2, 1.6) is 10 m ahead and 2 m left of the camera at (1.5, 0, 1.6): optical x = -2, y = 0, z = 10
    uv, ok = project(transform(np.array([[11.5, 2.0, 1.6]]), t_cam_base()), CAM)
    np.testing.assert_allclose(uv, [[W / 2 - 64.0, H / 2]], atol=1e-9)
    assert ok.all()
    ids = np.full((H, W), 255, np.uint8)
    ids[178:183, 254:259] = VEHICLE  # only a patch around the projected pixel carries a label
    out = paint_points(with_i(np.array([[11.5, 2.0, 1.6]])), one_hot_scores(ids, K), CAM, t_cam_base())
    assert painted_class(out)[0] == VEHICLE


def test_paint_points_known_box():
    rng = np.random.default_rng(0)
    T = t_cam_base()
    box = box_corners(12, 16.5, -0.9, 0.9, 0.0, 1.5)
    ids = hull_mask(box, T, VEHICLE, np.full((H, W), ROAD, np.uint8))
    inside = (
        box_surface_points(box, 4000, rng) * 0.98 + box.mean(0) * 0.02
    )  # just inside the outline: the filled hull is pixel-quantised
    out = paint_points(with_i(inside), one_hot_scores(ids, K), CAM, T)
    assert (painted_class(out) == VEHICLE).mean() >= 0.99
    outside = box_surface_points(
        box_corners(12, 16.5, 3.0, 8.0, 0.0, 1.5), 4000, rng
    )  # clear of the silhouette
    assert (
        painted_class(paint_points(with_i(outside), one_hot_scores(ids, K), CAM, T)) == VEHICLE
    ).mean() <= 0.01


def test_paint_points_behind_camera_unpainted():
    ids = np.full((H, W), VEHICLE, np.uint8)
    out = paint_points(
        with_i(np.array([[-5.0, 0.0, 1.6], [1.5, 0.0, 1.6]])), one_hot_scores(ids, K), CAM, t_cam_base()
    )
    assert (out[:, -1] == 0).all() and (out[:, 4 : 4 + K] == 0).all()


def test_paint_points_outside_image_unpainted():
    ids = np.full((H, W), VEHICLE, np.uint8)
    out = paint_points(with_i(np.array([[11.5, 30.0, 1.6]])), one_hot_scores(ids, K), CAM, t_cam_base())
    assert out[0, -1] == 0


def test_paint_depth_gate_rejects_occluded():
    ids = np.full((H, W), VEHICLE, np.uint8)
    pt = with_i(np.array([[19.5, 0.0, 1.6]]))  # z_cam = 18
    depth = np.full((H, W), 10.0, np.float32)  # surface seen at its pixel is 8 m nearer
    args = (pt, one_hot_scores(ids, K), CAM, t_cam_base())
    assert paint_points(*args, depth=depth, depth_tol=1.0)[0, -1] == 0
    assert paint_points(*args)[0, -1] == 1
    assert paint_points(*args, depth=np.full((H, W), np.nan, np.float32))[0, -1] == 1  # NaN depth: ungated
    assert paint_points(*args, depth=np.full((H, W), 1000.0, np.float32))[0, -1] == 1  # sky: ungated


def occlusion_scene(rng):
    """A car 8.5 m ahead (camera frame) hides most of a pedestrian 22.5 m ahead; LiDAR sits 1.5 m back, 0.3 m up."""
    T = t_cam_base()
    car = box_corners(10, 10, -1.0, 1.0, 0.0, 1.5)
    ped = box_corners(24, 24, 2.2, 2.8, 0.0, 1.8)
    ids = hull_mask(ped, T, PERSON, np.full((H, W), ROAD, np.uint8))
    depth = np.full((H, W), 100.0, np.float32)
    ped_m = hull_mask(ped, T, 1, np.zeros((H, W), np.uint8)).astype(bool)
    depth[ped_m] = 22.5
    car_m = hull_mask(car, T, 1, np.zeros((H, W), np.uint8)).astype(bool)
    ids[car_m], depth[car_m] = VEHICLE, 8.5
    yz = rng.uniform([2.2, 0.0], [2.8, 1.8], (3000, 2))  # points on the pedestrian plane
    lidar_pts = np.column_stack([np.full(3000, 24.0), yz[:, 0], yz[:, 1] - 1.9]) + [
        0.0,
        0.0,
        1.9,
    ]  # lidar -> base
    return T, ids, depth, lidar_pts, (ped_m & car_m).sum() / ped_m.sum()


def test_paint_depth_gate_halves_bleeding():
    T, ids, depth, pts, overlap = occlusion_scene(np.random.default_rng(1))
    assert overlap > 0.3  # the scene really does hide part of the pedestrian
    scores = one_hot_scores(ids, K)

    def wrong(d):
        out = paint_points(with_i(pts), scores, CAM, T, depth=d)
        c = painted_class(out)
        return ((c != PERSON) & (c >= 0)).mean()

    assert wrong(None) > 0.2
    assert wrong(depth) <= 0.5 * wrong(None)


def test_one_hot_scores_sum_to_one():
    ids = np.array([[0, 2], [255, 7]], np.uint8)
    s = one_hot_scores(ids, K)
    assert s.dtype == np.float16 and s.shape == (2, 2, K)
    np.testing.assert_array_equal(s.sum(2), [[1, 1], [0, 1]])


def edge_scene(rng):
    T = t_cam_base()
    box = box_corners(12, 16.5, -0.9, 0.9, 0.0, 1.5)
    ids = hull_mask(box, T, VEHICLE, np.full((H, W), ROAD, np.uint8))
    dist = distance_transform_edt(ids == VEHICLE)
    pts = box_surface_points(box, 20000, rng)
    uv, ok = project(transform(pts, T), CAM)
    d = dist[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
    keep = np.flatnonzero(ok)
    return ids, pts[keep], d


def mispaint(ids, pts, T):
    return painted_class(paint_points(with_i(pts), one_hot_scores(ids, K), CAM, T)) != VEHICLE


def extra_mispaint(ids, pts):
    base = mispaint(ids, pts, t_cam_base())

    def extra(**kw):  # extra mispaint over all box points, worst of both signs
        return max(
            (mispaint(ids, pts, t_cam_base(**{k: s * v for k, v in kw.items()})) & ~base).mean()
            for s in (1, -1)
        )

    return extra


def test_paint_calibration_sensitivity(tmp_path):
    ids, pts, d = edge_scene(np.random.default_rng(2))
    extra = extra_mispaint(ids, pts)
    edge, interior = (d >= 1) & (d <= 3), d >= 10
    base = mispaint(ids, pts, t_cam_base())
    yaw = mispaint(ids, pts, t_cam_base(dyaw=np.radians(1.0)))
    assert yaw[edge].mean() > 2 * max(base[edge].mean(), 0.01)
    assert yaw[interior].mean() - base[interior].mean() < 0.01

    grid = {
        "yaw_deg": {str(a): extra(dyaw=np.radians(a)) for a in (0.1, 0.2, 0.3, 0.5, 1.0)},
        "offset_cm": {str(o): extra(dy=o / 100) for o in (5, 10, 15, 20)},
    }
    v, dt_list = 15.0, (0.0, 0.01, 0.02, 0.03, 0.05)
    T_ref = pose_matrix(0, 0, 0, 0, 0, 0)  # ego frame now; the cloud is dt old, the ego has since moved v*dt
    time_grid = {}
    for dt in dt_list:
        T_pts = pose_matrix(-v * dt, 0, 0, 0, 0, 0)
        stale = pts + [v * dt, 0, 0]  # same static points seen from the older ego pose
        time_grid[f"{dt * 1000:.0f}ms"] = {
            "uncompensated": float((mispaint(ids, stale, t_cam_base()) & ~base).mean()),
            "compensated": float(
                (mispaint(ids, compensate_points(stale, 0.0, dt, T_pts, T_ref), t_cam_base()) & ~base).mean()
            ),
        }
    grid["time"] = time_grid
    (tmp_path / "sensitivity.json").write_text(json.dumps(grid, indent=2))
    assert time_grid["50ms"]["compensated"] < 1e-9


def visible_faces(pts) -> np.ndarray:
    """Front (x = 12) and top (z = 1.5) faces of the edge_scene box: the camera (y = 0, z = 1.6) sees nothing else."""
    return (np.isclose(pts[:, 0], 12.0) | np.isclose(pts[:, 2], 1.5)) & (pts[:, 0] >= 12.0)


def combined_extra(ids, pts, **kw):
    """Extra wrong-or-lost paint under 0.3 deg + 10 cm (worst sign pair) and the share of points that lose paint."""
    sc = one_hot_scores(ids, K)
    base = painted_class(paint_points(with_i(pts), sc, CAM, t_cam_base(), **kw)) != VEHICLE
    worst, lost = 0.0, 0.0
    for sgn in (1, -1):
        out = paint_points(with_i(pts), sc, CAM, t_cam_base(dyaw=sgn * np.radians(0.3), dy=sgn * 0.10), **kw)
        worst = max(worst, ((painted_class(out) != VEHICLE) & ~base).mean())
    lost = (paint_points(with_i(pts), sc, CAM, t_cam_base(), **kw)[:, -1] == 0).mean()
    return worst, lost


def test_paint_tolerance_at_0p3deg_and_10cm():
    ids, pts, _ = edge_scene(np.random.default_rng(2))
    vis = pts[visible_faces(pts)]
    plain, _ = combined_extra(ids, vis)
    assert plain > 0.05  # the bare projection misses the bar: the margin below is what fixes it
    margin, lost = combined_extra(ids, vis, calib=(0.3, 0.10))
    assert margin <= 0.05
    print(f"visible faces: plain {plain:.3f} -> margin {margin:.3f}; paint lost {lost:.3f}")


def test_paint_nan_scores_unpainted():
    scores = np.zeros((H, W, K), np.float16)
    scores[178:183, 254:259] = np.nan
    out = paint_points(with_i(np.array([[11.5, 2.0, 1.6]])), scores, CAM, t_cam_base())
    assert out[0, -1] == 0 and (out[0, 4 : 4 + K] == 0).all()


def test_drop_paint_zeroes_scores_and_flag():
    rng = np.random.default_rng(0)
    pts = np.random.default_rng(1).uniform(1, 2, (50, 4 + K + 1)).astype(np.float32)
    out = drop_paint(pts, 1.0, rng)
    assert (out[:, 4:13] == 0).all()
    np.testing.assert_array_equal(out[:, :4], pts[:, :4])
    np.testing.assert_array_equal(drop_paint(pts, 0.0, rng), pts)
    assert (pts[:, 4:13] > 0).all()  # input not modified


def test_paint_with_mode_none_is_identity():
    pts = with_i(np.array([[11.5, 2.0, 1.6]]))
    assert paint_with_mode("none", pts, None, None, CAM, t_cam_base()) is pts


def test_paint_with_mode_oracle_uses_gt_scores():
    tags = np.zeros((H, W), np.uint8)
    tags[178:183, 254:259] = 14  # CARLA tag 14 = car -> vehicle
    pts = with_i(np.array([[11.5, 2.0, 1.6]]))
    out = paint_with_mode("oracle", pts, tags, None, CAM, t_cam_base())
    assert painted_class(out)[0] == VEHICLE and out[0, 4 + VEHICLE] == 1.0
    assert paint_with_mode("onehot", pts, tags, GtSegmenter(), CAM, t_cam_base()).shape == (1, 4 + K + 1)
