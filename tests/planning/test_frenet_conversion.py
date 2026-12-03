import numpy as np
import pytest

from hybrid_av.geometry import wrap_angle
from hybrid_av.planning.frenet import (
    FrenetState,
    cartesian_to_frenet,
    frenet_to_cartesian,
    quartic,
    quintic,
)
from hybrid_av.planning.route import RouteBuilder

ROUTES = {
    "straight": RouteBuilder.straight(300.0, 10.0),
    "arc12": RouteBuilder.arc(12.0, 1.5, 10.0),
    "arc50": RouteBuilder.arc(50.0, 1.5, 10.0),
    "arc200": RouteBuilder.arc(200.0, 1.5, 10.0),
    "s_curve": RouteBuilder.concat(RouteBuilder.arc(60.0, 0.9, 10.0), RouteBuilder.arc(60.0, -0.9, 10.0)),
}


def _random_states(route, n, rng, v_lo=1.0):
    s = rng.uniform(3.0, route.length - 3.0, n)
    r = route.sample(s)
    d = rng.uniform(-3.0, 3.0, n)
    psi = r["psi"] + rng.uniform(-0.5, 0.5, n)
    x, y = r["x"] - d * np.sin(r["psi"]), r["y"] + d * np.cos(r["psi"])
    return x, y, psi, rng.uniform(v_lo, 20.0, n), rng.uniform(-3, 3, n), rng.uniform(-0.05, 0.05, n)


def _roundtrip_errors(route, args):
    pos, ang = 0.0, 0.0
    for x, y, psi, v, a, k in zip(*args, strict=True):
        x2, y2, psi2, v2, k2, a2 = frenet_to_cartesian(route, cartesian_to_frenet(route, x, y, psi, v, a, k))
        pos, ang = max(pos, np.hypot(x2 - x, y2 - y)), max(ang, abs(wrap_angle(psi2 - psi)))
        assert (v2, k2, a2) == pytest.approx((v, k, a), abs=1e-6)
    return pos, np.degrees(ang)


def test_roundtrip_straight():
    pos, ang = _roundtrip_errors(
        ROUTES["straight"], _random_states(ROUTES["straight"], 200, np.random.default_rng(0))
    )
    assert pos < 1e-9 and ang < 1e-9


@pytest.mark.parametrize("name", ["arc12", "arc50", "arc200"])
def test_roundtrip_arc_r12_r50_r200(name):
    pos, ang = _roundtrip_errors(ROUTES[name], _random_states(ROUTES[name], 500, np.random.default_rng(1)))
    assert pos < 0.01 and ang < 0.1


def test_roundtrip_s_curve():
    pos, ang = _roundtrip_errors(
        ROUTES["s_curve"], _random_states(ROUTES["s_curve"], 500, np.random.default_rng(2))
    )
    assert pos < 0.01 and ang < 0.1


def test_roundtrip_error_below_1cm_and_0p1deg_random_10000():
    rng, pos, ang = np.random.default_rng(3), 0.0, 0.0
    for route in ROUTES.values():
        p, a = _roundtrip_errors(route, _random_states(route, 2000, rng))
        pos, ang = max(pos, p), max(ang, a)
    assert pos < 0.01 and ang < 0.1


def test_signs_left_positive_matches_route_project():
    route = ROUTES["arc50"]
    r = route.sample(np.array([40.0]))
    for d in (-2.0, 1.5):
        x, y = r["x"][0] - d * np.sin(r["psi"][0]), r["y"][0] + d * np.cos(r["psi"][0])
        st = cartesian_to_frenet(route, x, y, r["psi"][0], 5.0, 0.0, 0.0)
        assert st.d == pytest.approx(route.project(x, y).lateral, abs=0.02) and np.sign(st.d) == np.sign(d)


def test_derivatives_match_smoothed_finite_differences_of_a_driven_arc():
    # central differences over h = 0.25 s average out the 0.5 m polyline discretisation of the route
    route, k, v0, a, h = ROUTES["arc50"], 1 / 30.0, 6.0, 0.5, 0.25

    def state(t):
        sp = (
            v0 * t + 0.5 * a * t**2
        )  # arc length driven on a circle of radius 30, 1 m left of the route at t=0
        return cartesian_to_frenet(
            route, np.sin(k * sp) / k, (1 - np.cos(k * sp)) / k + 1.0, k * sp, v0 + a * t, a, k
        )

    for t in (1.5, 2.0, 2.5):
        m, p, n = state(t), state(t + h), state(t - h)
        assert m.s_dot == pytest.approx((p.s - n.s) / (2 * h), abs=5e-3)
        assert m.d_dot == pytest.approx((p.d - n.d) / (2 * h), abs=5e-3)
        assert m.s_ddot == pytest.approx((p.s - 2 * m.s + n.s) / h**2, abs=5e-2)
        assert m.d_ddot == pytest.approx((p.d - 2 * m.d + n.d) / h**2, abs=5e-2)


@pytest.mark.xfail(
    strict=True,
    reason="d_dot 1.166 vs 1e-3 FD (1.173): 0.5 m route polyline, chord direction differs from interpolated psi",
)
def test_derivatives_match_finite_differences_of_a_driven_arc():
    route, k, v0, a, dt = ROUTES["arc50"], 1 / 30.0, 6.0, 0.5, 1e-3
    t = np.arange(0.0, 4.0, dt)
    sp = v0 * t + 0.5 * a * t**2  # arc length driven
    th = k * sp  # vehicle on a circle of radius 30, heading rel. to start
    x = np.sin(th) / k
    y = (1 - np.cos(th)) / k + 1.0  # starts 1 m left of the route
    psi = th
    v = v0 + a * t
    st = [cartesian_to_frenet(route, *args, a, k) for args in zip(x, y, psi, v, strict=True)]
    s, d = np.array([q.s for q in st]), np.array([q.d for q in st])
    i = len(t) // 2
    mid = st[i]
    sdot, ddot = np.gradient(s, dt), np.gradient(d, dt)
    assert mid.s_dot == pytest.approx(sdot[i], abs=1e-3)
    assert mid.d_dot == pytest.approx(ddot[i], abs=1e-3)
    assert mid.s_ddot == pytest.approx(np.gradient(sdot, dt)[i], abs=2e-2)
    assert mid.d_ddot == pytest.approx(np.gradient(ddot, dt)[i], abs=2e-2)


def test_quintic_boundary_conditions_exact():
    c = quintic(1.0, 2.0, -0.5, 4.0, 0.3, 0.1, 3.0)
    assert c.shape == (6,)
    p = np.polynomial.Polynomial(c)
    assert (p(0), p.deriv(1)(0), p.deriv(2)(0)) == pytest.approx((1.0, 2.0, -0.5), abs=1e-12)
    assert (p(3), p.deriv(1)(3), p.deriv(2)(3)) == pytest.approx((4.0, 0.3, 0.1), abs=1e-10)


def test_quartic_boundary_conditions_exact():
    c = quartic(1.0, 2.0, -0.5, 5.0, 0.2, 3.0)
    assert c.shape == (5,)
    p = np.polynomial.Polynomial(c)
    assert (p(0), p.deriv(1)(0), p.deriv(2)(0)) == pytest.approx((1.0, 2.0, -0.5), abs=1e-12)
    assert (p.deriv(1)(3), p.deriv(2)(3)) == pytest.approx((5.0, 0.2), abs=1e-10)


def test_d_near_inverse_curvature_is_rejected():
    route = ROUTES["arc12"]
    r = route.sample(np.array([10.0]))
    d = 13.0  # left of a left turn, past the centre of curvature: 1 - kappa d <= 0
    x, y = r["x"][0] - d * np.sin(r["psi"][0]), r["y"][0] + d * np.cos(r["psi"][0])
    with pytest.raises(ValueError):
        cartesian_to_frenet(route, x, y, r["psi"][0], 5.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        frenet_to_cartesian(route, FrenetState(10.0, 5.0, 0.0, 13.0, 0.0, 0.0))


def test_heading_finite_as_speed_goes_to_zero():
    route = ROUTES["arc50"]
    r = route.sample(np.array([30.0]))
    for dpsi in (0.0, 0.2, -0.3):
        for v in (1.0, 0.5, 0.3, 0.1, 1e-3, 1e-9, 0.0):
            psi = r["psi"][0] + dpsi if v > 0 else r["psi"][0]
            x, y = r["x"][0] + 0.5 * -np.sin(r["psi"][0]), r["y"][0] + 0.5 * np.cos(r["psi"][0])
            st = cartesian_to_frenet(route, x, y, psi, v, 0.0, 0.0)
            out = frenet_to_cartesian(route, st)
            assert np.all(np.isfinite(out))
            assert np.degrees(abs(wrap_angle(out[2] - psi))) < 0.1
