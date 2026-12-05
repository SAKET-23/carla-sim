import numpy as np

from hybrid_av.eval.synthetic_nav import make_run


def _path():
    s = np.linspace(0, 200, 41)
    return np.stack([s, 10 * np.sin(s / 40)], 1), np.full(41, 10.0)


def test_synthetic_run_deterministic():
    a, b = make_run(*_path(), seed=3), make_run(*_path(), seed=3)
    c = make_run(*_path(), seed=4)
    for f in ("odom", "imu_accel", "imu_gyro", "wheel_v", "gnss_xyz", "gt_xyz"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    assert not np.array_equal(a.gnss_xyz, c.gnss_xyz)


def test_synthetic_run_shapes_and_rates():
    r = make_run(*_path(), seed=0)
    n = len(r.t)
    assert np.allclose(np.diff(r.t), 0.05)
    assert r.odom.shape == (n, 4, 4) and r.imu_accel.shape == (n, 3) and r.gnss_xyz.shape == (n, 3)
    assert abs(r.gnss_ok.mean() - 0.5) < 0.02  # 10 Hz on a 20 Hz tick
    assert abs(r.arc[-1] - 200) < 15
