import cv2
import numpy as np

from hybrid_av.sensors.calibration import Pinhole, epipolar_check
from hybrid_av.sensors.stereo import (
    decode_carla_depth,
    depth_to_points,
    disparity_sgbm,
    disparity_to_depth,
    synth_pair,
)

W, H, FX, B = 960, 540, 480.0, 0.54
CAM = Pinhole(FX, FX, W / 2, H / 2, W, H)


def test_depth_decode_matches_docs():
    px = np.array([[[0, 0, 255, 255], [255, 255, 255, 255]]], np.uint8)
    d = decode_carla_depth(px)
    assert abs(d[0, 0] - 255 / 16777215 * 1000) < 1e-6 and abs(d[0, 0] - 0.0152) < 1e-4
    assert abs(d[0, 1] - 1000.0) < 1e-3


def test_decode_depth_sky_excluded():
    px = np.zeros((2, 2, 4), np.uint8)
    px[..., 0] = 255  # B = 255: 65535*255/16777215*1000 ~ 996 m, decoded as is
    assert decode_carla_depth(px).min() > 100
    d = np.array([[20.0, 150.0], [59.0, 900.0]], np.float32)
    pts = depth_to_points(d, Pinhole(100, 100, 1, 1, 2, 2), max_range=60.0)
    assert sorted(pts[:, 2].tolist()) == [20.0, 59.0]


def test_disparity_to_depth_known():
    z = disparity_to_depth(np.array([12.96, np.nan], np.float32), 480.0, 0.54)
    assert abs(z[0] - 20.0) < 1e-4 and np.isnan(z[1])


def _texture(rng, shape=(H, W)):
    return rng.integers(0, 256, shape).astype(np.uint8)


def test_sgbm_recovers_synthetic_disparity():
    left = _texture(np.random.default_rng(0))
    right = np.roll(left, -12, axis=1)  # right(u) = left(u + 12): disparity exactly 12 px
    d = disparity_sgbm(left, right)
    v = d[:, 120:-20]
    assert abs(np.nanmedian(v) - 12.0) <= 0.5 and np.isfinite(v).mean() > 0.5


def test_sgbm_invalid_is_nan():
    g = np.full((H, W), 128, np.uint8)
    d = disparity_sgbm(g, g)
    assert np.isnan(d).mean() > 0.8
    assert not np.any(d[np.isfinite(d)] <= 0.0)


def test_depth_error_follows_geometry():
    rng = np.random.default_rng(1)
    for z in (10.0, 20.0, 40.0):
        d = np.full((H, W), FX * B / z) + rng.normal(0, 0.25, (H, W))
        rel = (disparity_to_depth(d.astype(np.float32), FX, B) - z) / z
        assert abs(np.sqrt(np.mean(rel**2)) / (z * 0.25 / (FX * B)) - 1) < 0.15


def _ground(h_cam=1.6):
    v = np.arange(H, dtype=np.float64)[:, None] - H / 2
    d = np.broadcast_to(B * np.maximum(v, 0.0) / h_cam, (H, W))
    with np.errstate(divide="ignore"):
        z = np.where(d > 0, FX * B / np.maximum(d, 1e-9), np.inf)
    return d, z


def test_relative_error_grows_linearly_with_range():
    d_true, z_true = _ground()
    depth = np.where(np.isfinite(z_true), z_true, 1000.0).astype(np.float32)
    left, right = synth_pair(depth, FX, B, np.random.default_rng(0))
    d = disparity_sgbm(left, right)
    z = disparity_to_depth(d, FX, B)
    ok = np.isfinite(d) & (d_true > 1.0)
    ok[:, :110] = False
    rel = np.abs(z - z_true) / z_true

    def mean_rel(lo, hi):
        m = ok & (z_true >= lo) & (z_true < hi)
        assert m.sum() > 1000
        return rel[m].mean()

    assert 1.4 <= mean_rel(20, 40) / mean_rel(10, 20) <= 2.6
    assert np.abs(d - d_true)[ok & (z_true < 60)].mean() <= 0.65


def test_depth_error_vs_injected_yaw():
    rng = np.random.default_rng(2)
    z0 = 20.0
    left, right = synth_pair(np.full((H, W), z0, np.float32), FX, B, rng)
    K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1.0]])
    t = np.radians(0.3)  # true yaw of the right camera about its y axis: image warp H = K R_y K^-1
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    bad = cv2.warpPerspective(
        right, K @ R @ np.linalg.inv(K), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    def err(r):
        z = disparity_to_depth(disparity_sgbm(left, r), FX, B)
        return np.nanmean(np.abs(z[:, 120:] - z0) / z0)

    assert err(bad) > 1.1 * err(right)
    _, kept, verdict = epipolar_check(left, right)
    assert verdict == "ok" and kept > 0
    _, kept, verdict = epipolar_check(left, bad)
    assert verdict == "flagged" and kept > 0


def test_pseudo_lidar_on_plane():
    pts = depth_to_points(np.full((H, W), 20.0, np.float32), CAM, 60.0)
    assert pts.dtype == np.float32 and pts.shape == (H * W, 3)
    assert np.all(np.abs(pts[:, 2] - 20.0) < 0.2)
    assert abs(np.ptp(pts[:, 0]) / (W * 20.0 / FX) - 1) < 0.02


def test_depth_to_points_empty():
    assert depth_to_points(np.full((H, W), np.nan, np.float32), CAM, 60.0).shape == (0, 3)
