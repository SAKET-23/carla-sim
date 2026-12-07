import numpy as np
import pytest

from hybrid_av.eval.synthetic_targets import make_scenario
from hybrid_av.geometry import base_to_world
from hybrid_av.tracking.imm import ImmConfig, ImmState, imm_combine, imm_mix, imm_predict, imm_update, pi_at

CFG = ImmConfig()
R_BOX = np.diag([0.3**2, 0.3**2, 0.1**2])


def _h(x):
    return x[[0, 1, 4]]


def _H(x):
    H = np.zeros((3, 7))
    H[0, 0] = H[1, 1] = H[2, 4] = 1.0
    return H


def _init(z, v=15.0):
    x = np.array([z[0], z[1], 0.8, v, z[2], 0.0, 0.0])
    P = np.diag([0.5**2, 0.5**2, 0.5**2, 5.0**2, 0.3**2, 0.5**2, 2.0**2])
    return ImmState(np.tile(x, (3, 1)), np.tile(P, (3, 1, 1)), np.full(3, 1 / 3))


def _box_world(box, ego):
    p = base_to_world(np.array([box.x, box.y]), ego)
    return np.array([p[0], p[1], box.yaw + ego.psi])


def run_scenario(seed, cfg=CFG):
    """IMM over the straight_turn_brake target; returns times, mu (T, 3) and combined states (T, 7)."""
    sc = make_scenario("straight_turn_brake", seed)
    s, mus, xs, ts = None, [], [], []
    for i, t in enumerate(sc.t):
        if not sc.boxes[i]:
            continue
        z = _box_world(sc.boxes[i][0], sc.ego[i])
        if s is None:
            s = _init(z)
        else:
            s = imm_predict(s, 0.05, cfg)
            s = imm_update(s, z, _h, _H, R_BOX, wrap=(2,))
        mus.append(s.mu)
        xs.append(imm_combine(s)[0])
        ts.append(t)
    return np.array(ts), np.array(mus), np.array(xs)


def _state(headings, mu=(0.5, 0.5, 0.0)):
    x = np.zeros((3, 7))
    x[:, 4] = headings
    return ImmState(x, np.tile(np.eye(7), (3, 1, 1)), np.array(mu))


def test_mix_conserves_probability():
    s = _init(np.array([0.0, 0.0, 0.0]))
    pi = pi_at(CFG, 0.05)
    assert imm_mix(s, pi).mu.sum() == pytest.approx(1.0)
    s = imm_predict(s, 0.05, CFG)
    assert s.mu.sum() == pytest.approx(1.0)
    s = imm_update(s, np.array([0.7, 0.1, 0.0]), _h, _H, R_BOX, wrap=(2,))
    assert s.mu.sum() == pytest.approx(1.0)


def test_mix_angle_wrap():
    a, b = np.radians(179.0), np.radians(-179.0)
    m = imm_mix(_state([a, b, 0.0]), np.full((3, 3), 1 / 3))
    assert np.allclose(np.abs(m.x[:, 4]), np.pi, atol=np.radians(2.0))
    # spread term uses the wrapped difference: no 358 degree variance
    assert m.P[0, 4, 4] < 1.1  # input variance 1


def test_covariance_psd():
    s = _init(np.array([0.0, 0.0, 0.0]))
    rng = np.random.default_rng(0)
    for k in range(1000):
        s = imm_predict(s, 0.05, CFG)
        s = imm_update(
            s, np.array([0.75 * (k + 1), 0.0, 0.0]) + rng.normal(scale=0.3, size=3), _h, _H, R_BOX, wrap=(2,)
        )
    _, P = imm_combine(s)
    assert np.allclose(P, P.T)
    assert np.linalg.eigvalsh(P).min() >= -1e-12


def test_pi_dt_invariance():
    assert np.allclose(pi_at(CFG, 0.1), pi_at(CFG, 0.05) @ pi_at(CFG, 0.05), atol=1e-9)


def test_probabilities_switch():
    runs = [run_scenario(seed) for seed in range(20)]
    t = runs[0][0]
    mu = np.mean([r[1] for r in runs], axis=0)
    assert (mu[(t >= 5.0) & (t < 8.0), 2] > 0.5).all()  # CTRV from 1 s after the turn starts
    assert (mu[t >= 9.0, 1] > 0.5).all()  # CA from 1 s after braking starts


def test_low_speed_freezes_heading():
    s = _init(np.array([0.0, 0.0, 0.0]), v=0.2)
    s.x[:, 5] = 0.4
    assert imm_combine(s)[0][5] == 0.0


def test_mu_floor():
    s = _init(np.array([0.0, 0.0, 0.0]))
    s.x[0, 0] = 1e3  # model 0 wildly inconsistent with the measurement
    s = imm_update(s, np.array([0.0, 0.0, 0.0]), _h, _H, R_BOX, wrap=(2,))
    assert s.mu.min() >= 1e-4 - 1e-12


def test_predict_batch_matches_per_model_functions():
    from hybrid_av.tracking.imm import ca_predict, ctrv_predict, cv7_predict, imm_mix, imm_predict_batch

    rng = np.random.default_rng(1)
    cfg, dt = ImmConfig(), 0.05
    x = rng.normal(size=(4, 3, 7))
    x[:, :, 3] = rng.uniform(0, 15, (4, 3))
    x[1, :, 5] = 0.0  # CTRV Taylor branch
    A = rng.normal(size=(4, 3, 7, 7))
    P = A @ A.swapaxes(-1, -2) + np.eye(7)
    mu = rng.dirichlet(np.ones(3), 4)
    bx, bP, bmu = imm_predict_batch(x, P, mu, dt, cfg)
    for n in range(4):
        m = imm_mix(ImmState(x[n], P[n], mu[n]), pi_at(cfg, dt))
        fs = [(cv7_predict, (cfg.q_v, cfg.q_psi)), (ca_predict, cfg.q_jerk), (ctrv_predict, cfg.q_psidd)]
        for j, (f, q) in enumerate(fs):
            ex, eP = f(m.x[j], m.P[j], dt, q, q_frozen=cfg.q_frozen)
            np.testing.assert_allclose(bx[n, j], ex, atol=1e-9)
            np.testing.assert_allclose(bP[n, j], eP, atol=1e-8)
        np.testing.assert_allclose(bmu[n], m.mu, atol=1e-12)


def test_nested_noise_gives_ca_and_ctrv_the_cv_noise():
    import dataclasses

    from hybrid_av.tracking.imm import _PSI, _V, imm_predict_batch

    x, P, mu, dt = np.zeros((1, 3, 7)), np.tile(np.eye(7), (1, 3, 1, 1)), np.full((1, 3), 1 / 3), 0.05
    base = ImmConfig()
    _, P0, _ = imm_predict_batch(x, P, mu, dt, base)
    _, P1, _ = imm_predict_batch(x, P, mu, dt, dataclasses.replace(base, q_nest=1.0))
    np.testing.assert_allclose(P1[0, 0], P0[0, 0])  # CV unchanged
    np.testing.assert_allclose(P1[0, 1, _V, _V] - P0[0, 1, _V, _V], base.q_v * dt)
    np.testing.assert_allclose(P1[0, 1, _PSI, _PSI] - P0[0, 1, _PSI, _PSI], base.q_psi * dt)
    np.testing.assert_allclose(P1[0, 2, _V, _V] - P0[0, 2, _V, _V], base.q_v * dt)
    np.testing.assert_allclose(P1[0, 2, _PSI, _PSI] - P0[0, 2, _PSI, _PSI], base.q_psi * dt)
