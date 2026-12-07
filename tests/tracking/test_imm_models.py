import numpy as np
import pytest

from hybrid_av.tracking.imm import ca_predict, ctrv_predict, cv7_predict, motion_jacobian

PRED = {"cv": cv7_predict, "ca": ca_predict, "ctrv": ctrv_predict}
Q = {"cv": (0.5, 0.1), "ca": 1.0, "ctrv": 0.1}


def _fd_jacobian(model, x, dt, h=1e-6):
    J = np.zeros((7, 7))
    for j in range(7):
        e = np.zeros(7)
        e[j] = h
        xp = PRED[model](x + e, np.eye(7), dt, Q[model])[0]
        xm = PRED[model](x - e, np.eye(7), dt, Q[model])[0]
        J[:, j] = (xp - xm) / (2 * h)
    return J


@pytest.mark.parametrize("model", ["cv", "ca", "ctrv"])
def test_jacobian_matches_finite_difference(model):
    rng = np.random.default_rng(0)
    for _ in range(1000):
        x = np.array(
            [
                *rng.uniform(-50, 50, 3),
                rng.uniform(0, 20),
                rng.uniform(-np.pi, np.pi),
                rng.choice([-1, 1]) * rng.uniform(1e-3, 0.8),
                rng.uniform(-3, 3),
            ]
        )
        dt = rng.uniform(0.01, 0.2)
        J, J_fd = motion_jacobian(model, x, dt), _fd_jacobian(model, x, dt)
        assert np.allclose(J, J_fd, rtol=1e-6, atol=1e-8)


def test_ctrv_limit_is_cv():
    x = np.array([1.0, 2.0, 0.5, 12.0, 0.7, 1e-9, 0.0])
    xc, Pc = ctrv_predict(x, np.eye(7), 0.1, 0.0)
    xv, _ = cv7_predict(x, np.eye(7), 0.1, (0.0, 0.0))
    assert np.allclose(xc, xv, rtol=0, atol=1e-8)
    assert np.all(np.isfinite(Pc))


def test_ctrv_circle():
    w, dt = 0.5, (2 * np.pi / 0.5) / 100
    x0 = np.array([3.0, -2.0, 0.0, 10.0, 0.3, w, 0.0])
    x, P = x0.copy(), np.eye(7)
    for _ in range(100):
        x, P = ctrv_predict(x, P, dt, 0.0)
    assert np.allclose(x[:2], x0[:2], atol=1e-6)
    assert np.isclose((x[4] - x0[4]) % (2 * np.pi), 0.0, atol=1e-6) or np.isclose(
        (x[4] - x0[4]) % (2 * np.pi), 2 * np.pi, atol=1e-6
    )


@pytest.mark.parametrize("model", ["cv", "ca", "ctrv"])
def test_frozen_rows_keep_P_positive_definite(model):
    x, P = np.array([0, 0, 0, 10.0, 0.2, 0.1, 1.0]), np.eye(7)
    for _ in range(1000):
        x, P = PRED[model](x, P, 0.05, Q[model])
    assert np.linalg.eigvalsh((P + P.T) / 2).min() > 0


def test_ca_speed_integrates():
    x, _ = ca_predict(np.array([0, 0, 0, 5.0, 0, 0, 2.0]), np.eye(7), 1.0, 0.0)
    assert np.isclose(x[3], 7.0)
    assert np.isclose(x[0], 6.0)


def test_process_noise_blocks_are_continuous_white_noise():
    dt, qf = 0.1, 1e-4
    x = np.array([0, 0, 0, 10.0, 0.2, 0.3, 1.0])
    Z = np.zeros((7, 7))
    _, Q = cv7_predict(x, Z, dt, (0.5, 0.2))
    assert np.isclose(Q[3, 3], 0.5 * dt) and np.isclose(Q[4, 4], 0.2 * dt)
    assert np.isclose(Q[5, 5], qf) and np.isclose(Q[6, 6], qf)
    for pred, (i, j), froz in [(ca_predict, (3, 6), 5), (ctrv_predict, (4, 5), 6)]:
        _, Q = pred(x, Z, dt, 2.0)
        blk = 2.0 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        assert np.allclose(Q[np.ix_([i, j], [i, j])], blk)
        assert np.isclose(Q[froz, froz], qf)
