import numpy as np

from hybrid_av.sensors.calibration import pose_matrix
from hybrid_av.sensors.sync import compensate_points, interpolate_pose


def test_compensate_points_static_world():
    T_pts = pose_matrix(10.0, 2.0, 0.0, 0.0, 0.0, 0.3)
    T_ref = pose_matrix(10.75, 2.1, 0.0, 0.0, 0.0, 0.32)
    world = np.array([[30.0, -4.0, 1.2], [18.0, 5.0, 0.4]])
    to_base = lambda T: (world - T[:3, 3]) @ T[:3, :3]
    out = compensate_points(to_base(T_pts), 0.0, 0.05, T_pts, T_ref)
    np.testing.assert_allclose(out, to_base(T_ref), atol=1e-9)


def test_interpolate_pose_midpoint():
    A = pose_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    B = pose_matrix(2.0, 4.0, 0.0, 0.0, 0.0, np.pi / 2)
    T = interpolate_pose(0.5, [(0.0, A), (1.0, B)])
    np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3], pose_matrix(0, 0, 0, 0, 0, np.pi / 4)[:3, :3], atol=1e-9)
