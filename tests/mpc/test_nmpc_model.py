import numpy as np
import pytest

ca = pytest.importorskip("casadi")

from hybrid_av.mpc.nmpc import build_model
from hybrid_av.vehicle.dynamics import (
    f_blended,
    f_dynamic,
    f_pacejka,
    f_pacejka_dynamic,
)
from hybrid_av.vehicle.params import TyreParams, VehicleParams

P, T = VehicleParams(), TyreParams()


def test_pacejka_linear_limit_equals_f_dynamic():
    # f_pacejka_dynamic is the tyre part of f_pacejka; below 5 m/s f_pacejka also blends in the kinematic model
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = np.array([rng.uniform(3, 25), rng.uniform(-0.03, 0.03), rng.uniform(-0.01, 0.01), 0, 0, 0])
        u = np.array([rng.uniform(-0.005, 0.005), rng.uniform(-1, 1)])
        a = f_pacejka_dynamic(x, u, P, T, 1.0)
        b = f_dynamic(x, u, P)
        assert np.max(np.abs(a[1:3] - b[1:3])) / max(np.max(np.abs(b[1:3])), 1e-6) < 0.01


def test_casadi_numpy_model_agree():
    f = build_model().f
    rng = np.random.default_rng(1)
    for _ in range(50):
        X, Y, psi = rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-3, 3)
        vx, vy, r = rng.uniform(0, 25), rng.uniform(-1.5, 1.5), rng.uniform(-0.6, 0.6)
        d, ax = rng.uniform(-0.5, 0.5), rng.uniform(-3, 2)
        mu = rng.uniform(0.3, 1.0)
        x8 = np.array([X, Y, psi, vx, vy, r, d, ax])
        got = np.array(f(x8, [0.1, 0.5], mu)).ravel()
        ref6 = f_pacejka(np.array([vx, vy, r, X, Y, psi]), np.array([d, ax]), P, T, mu)
        want = np.array([ref6[3], ref6[4], ref6[5], ref6[0], ref6[1], ref6[2], 0.1, 0.5])
        np.testing.assert_allclose(got, want, atol=1e-9)


def test_smooth_floor_differentiable_at_zero_speed():
    m = build_model()
    x, u, mu = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("mu")
    jac = ca.Function("J", [x, u, mu], [ca.jacobian(m.f(x, u, mu), x)])
    for vx in (0.0, 0.1, 1.0):
        x0 = np.array([0, 0, 0, vx, 0.05, 0.02, 0.1, 0.0])
        assert np.all(np.isfinite(np.array(jac(x0, [0, 0], 1.0))))
        assert np.all(np.isfinite(np.array(m.f(x0, [0, 0], 1.0))))


def test_blend_matches_f_blended_below_3ms():
    x = np.array([1.0, 0.05, 0.1, 0.0, 0.0, 0.2])
    u = np.array([0.1, 0.5])
    a, b = f_pacejka(x, u, P, T), f_blended(x, u, P)
    assert np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-6) < 0.05
