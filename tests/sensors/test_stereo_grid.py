from pathlib import Path

import numpy as np

from hybrid_av.eval.costmap_iou import costmap_iou
from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.sensors.calibration import Pinhole
from hybrid_av.sensors.stereo import (
    depth_to_points,
    disparity_sgbm,
    disparity_to_depth,
    stereo_weights,
    synth_pair,
)
from hybrid_av.types import Costmap

W, H, FX, B, CAM_H = 960, 540, 480.0, 0.54, 1.5
CAM = Pinhole(FX, FX, W / 2, H / 2, W, H)
MEDIA = Path("runs/videos/x5_a5")


def test_stereo_weights_profile():
    z = np.array([0.0, 30.0, 60.0, 80.0])
    w = stereo_weights(np.stack([np.zeros(4), np.zeros(4), z], 1))
    assert w.dtype == np.float32
    np.testing.assert_allclose(w, [1.0, 0.75, 0.0, 0.0], atol=1e-6)


def test_voxel_update_weights_scale_log_odds():
    pt = np.array([[5.0, 0.0, 0.5]])
    base = VoxelGrid()
    base.update(pt, (0, 0, 0.5))
    for w, grid in ((0.5, VoxelGrid()), (None, VoxelGrid())):
        grid.update(pt, (0, 0, 0.5), weights=None if w is None else np.array([w]))
        d = grid.log_odds() - 0.0
        assert abs(d.max() - 0.85 * (1.0 if w is None else w)) < 1e-6
    np.testing.assert_array_equal(base.log_odds(), grid.log_odds())


def _cm(mask):
    cost = np.where(mask, 254, 0).astype(np.uint8)
    z = np.zeros(mask.shape, np.float32)
    return Costmap(cost, np.zeros(mask.shape, bool), z, z, 0.2, (0.0, 0.0), 0.0)


def test_costmap_iou_identical_is_one():
    m = np.zeros((10, 10), bool)
    m[2:5, 2:5] = True
    assert costmap_iou(_cm(m), _cm(m)) == 1.0


def test_costmap_iou_disjoint_is_zero():
    a, b = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[0:3, 0:3], b[6:9, 6:9] = True, True
    assert costmap_iou(_cm(a), _cm(b)) == 0.0


def test_costmap_iou_both_empty_is_one():
    e = np.zeros((10, 10), bool)
    assert costmap_iou(_cm(e), _cm(e)) == 1.0


def _scene_depth():
    """Camera 1.5 m above flat ground looking along +x; a 4 m wide, 2 m high wall 15 m ahead."""
    v, u = np.mgrid[0:H, 0:W]
    xn, yn = (u - CAM.cx) / FX, (v - CAM.cy) / FX
    with np.errstate(divide="ignore"):
        depth = np.where(yn > 1e-3, CAM_H / yn, np.inf)
    on_wall = (np.abs(xn * 15.0) <= 2.0) & (CAM_H - yn * 15.0 >= 0.0) & (CAM_H - yn * 15.0 <= 2.0)
    return np.where(on_wall, 15.0, depth).astype(np.float32)


def _cam_to_odom(
    p,
):  # optical (x right, y down, z fwd) -> odom (x fwd, y left, z up), camera at (0, 0, CAM_H)
    return np.stack([p[:, 2], -p[:, 0], CAM_H - p[:, 1]], 1)


def _costmap(pts, weights=None):
    g = VoxelGrid()
    g.update(pts, (0.0, 0.0, CAM_H), weights=weights)
    nx, ny, _ = g._n
    return build_costmap(
        g, np.zeros((nx, ny)), None, np.zeros((nx, ny), bool), r_inscribed=1.0, r_inflate=1.5, k=3.0
    )


def test_camera_only_costmap_matches_lidar_on_synthetic_wall():
    depth = _scene_depth()
    lidar = _cam_to_odom(depth_to_points(depth, CAM, 40.0))
    left, right = synth_pair(np.minimum(depth, 1e4), FX, B, np.random.default_rng(0))
    cam_pts = depth_to_points(disparity_to_depth(disparity_sgbm(left, right), FX, B), CAM, 40.0)
    cam_cm = _costmap(_cam_to_odom(cam_pts), stereo_weights(cam_pts))
    lidar_cm = _costmap(lidar)
    iou = costmap_iou(cam_cm, lidar_cm)
    MEDIA.mkdir(parents=True, exist_ok=True)
    (MEDIA / "iou.txt").write_text(f"{iou:.4f}\n")
    _save_png(lidar_cm, cam_cm, iou)
    assert iou >= 0.6


def _save_png(a, b, iou):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for x, c, t in ((ax[0], a, "LiDAR (analytic)"), (ax[1], b, "stereo (camera only)")):
        x.imshow(
            c.cost,
            origin="lower",
            extent=(c.origin[0], c.origin[0] + c.cost.shape[1] * c.res)
            + (c.origin[1], c.origin[1] + c.cost.shape[0] * c.res),
        )
        x.set_xlim(0, 30), x.set_ylim(-10, 10), x.set_title(t)
    fig.suptitle(f"costmap IoU {iou:.3f}")
    fig.savefig(MEDIA / "costmaps.png", dpi=80)
    plt.close(fig)
