import numpy as np
from scipy.spatial.transform import Rotation as R

from hybrid_av.localization.attitude import complementary_attitude


def _run(n, dt, accel, gyro, yaw):
    t = np.arange(n) * dt
    return t, complementary_attitude(
        t, np.tile(accel, (n, 1)), np.tile(gyro, (n, 1)), np.broadcast_to(yaw, n)
    )


def _euler(q):
    return R.from_quat(q).as_euler("ZYX")[:, ::-1]  # roll, pitch, yaw


def test_static_gravity_gives_level():
    _, q = _run(500, 0.01, [0, 0, 9.81], [0, 0, 0], 0.0)
    assert np.abs(_euler(q)[:, :2]).max() < 1e-3


def test_constant_yaw_rate_tracks():
    n, dt = 1000, 0.01
    yaw = 0.2 * np.arange(n) * dt
    t = np.arange(n) * dt
    q = complementary_attitude(t, np.tile([0, 0, 9.81], (n, 1)), np.tile([0, 0, 0.2], (n, 1)), yaw)
    assert np.abs(np.unwrap(_euler(q)[:, 2]) - yaw).max() < 0.02


def test_gyro_bias_bounded_by_compass():
    _, q = _run(6000, 0.01, [0, 0, 9.81], [0, 0, 0.01], 0.0)
    assert np.abs(_euler(q)[:, 2]).max() < 0.05


def test_yaw_unwrap_across_pi():
    n, dt = 600, 0.01
    t = np.arange(n) * dt
    yaw = np.angle(np.exp(1j * (3.0 + 0.1 * t)))  # wraps from +pi to -pi at t ~ 1.4 s
    q = complementary_attitude(t, np.tile([0, 0, 9.81], (n, 1)), np.tile([0, 0, 0.1], (n, 1)), yaw)
    assert np.abs(np.diff(np.unwrap(_euler(q)[:, 2]))).max() < 0.01
    assert (np.sum(q[1:] * q[:-1], axis=1) > 0).all()  # no quaternion sign flip


def test_quaternions_unit_norm():
    _, q = _run(100, 0.01, [1.0, 0.5, 9.7], [0.1, -0.1, 0.3], 0.4)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0)
