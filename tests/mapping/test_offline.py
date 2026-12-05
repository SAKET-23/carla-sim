import numpy as np

from hybrid_av.mapping.offline import (
    accumulate,
    chamfer,
    occupancy_iou,
    umeyama_se3_align,
    voxel_downsample,
)


def _pose(t, yaw=0.0):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def _grid(n=20, step=0.05):
    g = np.arange(n) * step
    x, y = np.meshgrid(g, g)
    return np.c_[x.ravel(), y.ravel(), np.zeros(n * n), np.ones(n * n)]


def test_accumulate_identity_pose_is_union():
    a, b = _grid(4), _grid(3) + 5
    out = accumulate([a, b], [np.eye(4)] * 2)
    assert out.shape == (len(a) + len(b), 4)
    np.testing.assert_allclose(out, np.vstack([a, b]))


def test_accumulate_applies_pose_translation():
    out = accumulate([np.array([[1.0, 0, 0, 7.0]])], [_pose([10, 0, 0])])
    np.testing.assert_allclose(out, [[11, 0, 0, 7.0]])


def test_voxel_downsample_one_point_per_voxel():
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 1, (500, 3)), rng.uniform(size=500)]
    out = voxel_downsample(p, 0.2)
    assert len(out) == len(np.unique(np.floor(p[:, :3] / 0.2), axis=0))
    assert len(np.unique(np.floor(out[:, :3] / 0.2), axis=0)) == len(out)


def test_voxel_downsample_centroid():
    p = np.array([[0.02, 0.02, 0.02, 1.0], [0.06, 0.04, 0.10, 3.0], [0.5, 0.5, 0.5, 9.0]])
    out = voxel_downsample(p, 0.2)
    got = out[np.argsort(out[:, 0])]
    np.testing.assert_allclose(got[0], [0.04, 0.03, 0.06, 2.0])
    np.testing.assert_allclose(got[1], [0.5, 0.5, 0.5, 9.0])


def test_chamfer_zero_for_same_cloud():
    assert chamfer(_grid(), _grid()) == 0.0


def test_chamfer_equals_known_shift():
    a = _grid(100, 0.02)[:, :3]  # a plane; the shift is off-plane so every NN distance is the shift
    assert abs(chamfer(a, a + [0, 0, 0.1]) - 0.1) < 1e-9


def test_iou_one_for_same_cloud():
    assert occupancy_iou(_grid(), _grid()) == 1.0


def test_iou_half_for_half_overlap():
    a = np.c_[np.arange(0.1, 4.0, 0.2), np.zeros(20), np.zeros(20)]  # 20 voxels
    b = a.copy()
    b[:, 0] += 2.0  # 10 voxels shared: 10 / 30
    assert abs(occupancy_iou(a, b) - 10 / 30) < 1e-9
    c = a[:10]
    assert abs(occupancy_iou(a, c) - 0.5) < 1e-9


def test_align_removes_rigid_offset():
    rng = np.random.default_rng(1)
    gt = np.cumsum(rng.normal(size=(30, 3)), axis=0)
    ang = 0.7
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    est = gt @ R.T + [3.0, -2.0, 1.0]
    T = umeyama_se3_align(est, gt)
    back = est @ T[:3, :3].T + T[:3, 3]
    assert np.abs(back - gt).max() < 1e-9
