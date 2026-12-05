import numpy as np

from hybrid_av.prediction.physics import PhysicsConfig, rollout_physics
from hybrid_av.types import ObjectClass, ObjectState, TrackDetail

CFG = PhysicsConfig(tau_a=1.5, tau_psi=1.5)  # the A5 design values, independent of the fitted defaults


def detail(v=10.0, psi=0.0, w=0.0, a=0.0, mu=(1.0, 0.0, 0.0), cls=ObjectClass.CAR, x0=(0.0, 0.0)):
    x = np.array([x0[0], x0[1], 0.0, v, psi, w, a])
    P = np.diag([0.25, 0.25, 0.1, 0.5, 0.01, 0.01, 0.1])
    obj = ObjectState(1, cls, x0[0], x0[1], 0.0, psi, 4.5, 1.8, 1.5, v * np.cos(psi), v * np.sin(psi))
    return TrackDetail(obj, x, P, np.array(mu), 0.9, False)


def test_straight_target_exact():
    h = rollout_physics(detail(v=10.0, psi=0.3), CFG)
    t = np.arange(31) * 0.1
    np.testing.assert_allclose(h.x, 10 * t * np.cos(0.3), atol=1e-9)
    np.testing.assert_allclose(h.y, 10 * t * np.sin(0.3), atol=1e-9)
    np.testing.assert_allclose(h.psi, 0.3)
    assert h.prob == 1.0


def test_braking_never_reverses():
    h = rollout_physics(detail(v=3.0, a=-6.0, mu=(0, 1, 0)), CFG)
    assert np.all(np.diff(h.x) >= -1e-12)  # heading 0: x never decreases
    assert h.x[-1] < 3.0 * 1.5  # stopped well short of constant velocity


def test_turn_decays():
    h = rollout_physics(detail(v=8.0, w=0.5, mu=(0, 0, 1)), CFG)
    dpsi = np.diff(h.psi) / 0.1
    assert dpsi[-1] < 0.2 * dpsi[0] + 1e-9 and dpsi[-1] > 0
    assert h.psi[-1] - h.psi[0] < 2 * np.pi * 0.5  # no full circle in 3 s
    assert h.psi[-1] - h.psi[0] < 0.5 * CFG.tau_psi + 1e-9  # bounded by w0*tau


def test_radius_grows_monotonic():
    h = rollout_physics(detail(w=0.2, a=-1.0, mu=(0, 0, 1)), CFG)
    assert np.all(np.diff(h.radius) >= -1e-12)
    assert h.radius[-1] > h.radius[0] and h.radius.max() <= CFG.r_max


def test_stationary_stays():
    h = rollout_physics(detail(v=0.1, psi=1.0, x0=(5.0, 2.0)), CFG)
    np.testing.assert_allclose(h.x, 5.0)
    np.testing.assert_allclose(h.y, 2.0)
    assert h.radius[-1] > h.radius[0]


def test_hypothesis_has_31_samples():
    h = rollout_physics(detail(), CFG)
    assert h.x.shape == h.y.shape == h.psi.shape == h.radius.shape == (31,)
    assert rollout_physics(detail(), CFG, steps=10).x.shape == (11,)


def test_ca_radius_uses_ca_process_noise():
    ca = rollout_physics(detail(mu=(0, 1, 0)), CFG)
    cv = rollout_physics(detail(mu=(1, 0, 0)), CFG)
    # the ellipse area: the along axis now carries the cross-covariance term, which can tip a single axis (1.907 vs 1.890 m)
    assert ca.radius[10] * ca.radius_across[10] < cv.radius[10] * cv.radius_across[10]


def test_ellipse_semi_axes_from_covariance():
    P = np.diag([4.0, 0.04, 0.1, 0.5, 0.01, 0.01, 0.1])  # along-heading variance 100x the across one
    d = detail(v=5.0)
    d = TrackDetail(d.obj, d.x, P, d.mu, d.score, d.coasting)
    h = rollout_physics(d, CFG)
    assert h.radius_across is not None and h.radius_across.shape == h.radius.shape
    assert np.all(h.radius_across <= h.radius + 1e-12)
    assert h.radius[0] > 5 * h.radius_across[0]  # heading 0: along is x


def test_ellipse_covers_the_true_covariance_ellipse_when_misaligned_with_heading():
    """P = diag(1, 0.01) with heading 45 deg: the support of the shipped ellipse is >= that of the 90 % covariance
    ellipse in every direction (the eigenvalue/projection mix gave 1.86 m where 2.15 m is the truth)."""
    rng = np.random.default_rng(0)
    cases = [(np.diag([1.0, 0.01]), np.pi / 4)]
    for _ in range(20):
        A = rng.normal(size=(2, 2))
        cases.append((A @ A.T, rng.uniform(-3, 3)))
    for P2, psi in cases:
        d = detail(v=5.0, psi=psi)
        P = d.P.copy()
        P[:2, :2] = P2
        h = rollout_physics(TrackDetail(d.obj, d.x, P, d.mu, d.score, d.coasting), PhysicsConfig(r_max=1e9))
        u, v = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
        for th in np.linspace(0, np.pi, 37):
            n = np.array([np.cos(th), np.sin(th)])
            ours = np.sqrt((h.radius[0] * (n @ u)) ** 2 + (h.radius_across[0] * (n @ v)) ** 2)
            assert ours >= np.sqrt(4.605 * n @ P2 @ n) - 1e-9


def test_acceleration_ignored_when_ca_model_improbable():
    """F9: a noisy tracker acceleration under a CV/CTRV track must not move the rollout."""
    h = rollout_physics(detail(v=10.0, a=2.0, mu=(1, 0, 0)), CFG)
    h0 = rollout_physics(detail(v=10.0, a=0.0, mu=(1, 0, 0)), CFG)
    np.testing.assert_allclose(h.x, h0.x, atol=1e-12)


def test_acceleration_below_its_noise_is_shrunk_but_confident_one_kept():
    ref = rollout_physics(detail(v=10.0, a=0.0, mu=(0, 1, 0)), CFG).x[-1]
    noisy = rollout_physics(detail(v=10.0, a=0.05, mu=(0, 1, 0)), CFG).x[-1]  # a^2 << P_aa = 0.1
    sure = rollout_physics(detail(v=10.0, a=-3.0, mu=(0, 1, 0)), CFG).x[-1]
    assert abs(noisy - ref) < 0.02
    assert ref - sure > 3.0


def test_yaw_rate_ignored_when_ctrv_model_improbable():
    h = rollout_physics(detail(v=10.0, w=0.3, mu=(1, 0, 0)), CFG)
    np.testing.assert_allclose(h.psi, 0.0, atol=1e-12)
