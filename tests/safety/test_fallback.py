import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.config import load_dataclass
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, MPCResult
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.safety.fallback import (
    FallbackConfig,
    FallbackSelector,
    a_stop,
    controlled_stop,
    pure_pursuit,
    stanley,
)
from hybrid_av.types import Control, EgoState, LocalTrajectory
from hybrid_av.vehicle.params import TyreParams, VehicleParams
from tests.mpc.helpers import straight_reference
from tests.mpc.legacy_qp_cases import capture, legacy_cases, qp_hash

P, CFG, G = VehicleParams(), FallbackConfig(), 9.81
DT = 0.05


def _traj(x, y, psi, v=10.0, t0=0.0):
    n = len(x)
    z = np.zeros(n)
    return LocalTrajectory(
        t=np.arange(n) * 0.1, x=x, y=y, psi=psi, v=np.full(n, v), kappa=z, a=z, status="ok", cost=0.0,
        t0=t0, d_left=z + 1.75, d_right=z - 1.75, specs=(),
    )  # fmt: skip


def _straight_traj(v=10.0, t0=0.0, n=41):
    x = np.arange(n) * v * 0.1
    return _traj(x, np.zeros(n), np.zeros(n), v, t0)


def _circle_traj(R, n=400, step=0.5):
    th = np.arange(n) * step / R
    return _traj(R * np.sin(th), R - R * np.cos(th), th)


def _ego(x=0.0, y=0.0, psi=0.0, v=10.0, t=0.0):
    return EgoState(t, x, y, psi, v, 0.0, 0.0)


def _res(status="solved", delta=0.0, ax=0.0):
    return MPCResult(Control(delta, ax), status, 0.001, np.zeros((21, 6)), 0.0, 0.0, 0.0)


ROUTE = RouteBuilder.straight(500, 13.9)
TRAJ = _straight_traj(t0=0.0)


def _step(sel, result=None, *, compute_s=0.001, traj_age_s=0.0, ego=None, traj=TRAJ, route=ROUTE, **kw):
    return sel.step(
        result=result, compute_s=compute_s, traj_age_s=traj_age_s, ego=ego or _ego(), mu_hat=1.0,
        traj=traj, route=route, **kw,
    )  # fmt: skip


def _rear_sim(steer_fn, R, v, steps, front=False):
    """Kinematic bicycle pivoting about the rear axle, starting on the CCW circle; returns (delta, front-axle y-error)."""
    L, b = P.L, P.b
    xr, yr, psi = 0.0, 0.0, 0.0
    deltas, errs = [], []
    for _ in range(steps):
        ego = _ego(xr + b * np.cos(psi), yr + b * np.sin(psi), psi, v)
        d = float(np.clip(steer_fn(ego), -0.7, 0.7))
        xr, yr, psi = xr + v * np.cos(psi) * DT, yr + v * np.sin(psi) * DT, psi + v * np.tan(d) / L * DT
        deltas.append(d)
        fx, fy = xr + L * np.cos(psi), yr + L * np.sin(psi)
        errs.append(abs(np.hypot(fx, fy - R) - R))
    return np.array(deltas), np.array(errs)


def test_pure_pursuit_straight_zero_steer():
    assert pure_pursuit(_ego(), _straight_traj(), P.L, P.b, CFG) == pytest.approx(0.0, abs=1e-12)


def test_pure_pursuit_circle_steady_state():
    R, v = 30.0, 5.0
    traj = _circle_traj(R)
    d, _ = _rear_sim(lambda e: pure_pursuit(e, traj, P.L, P.b, CFG), R, v, 300)
    r_eff = P.L / np.tan(d[-50:].mean())
    assert abs(r_eff - R) / R < 0.05


def test_stanley_circle_cross_track_bounded():
    R, v = 30.0, 5.0
    traj = _circle_traj(R)
    _, err = _rear_sim(lambda e: stanley(e, traj, P.a, CFG), R, v, 300)
    assert err[50:].max() < 1.0


def test_levels_entry_exit_hysteresis():
    sel = FallbackSelector(P, CFG)
    levels = [
        _step(sel, _res("fallback_shift"))[0], _step(sel, _res("fallback_shift"))[0],
        _step(sel, _res("fallback_brake"))[0],
    ]  # fmt: skip
    assert levels == [1, 1, 2]
    assert [_step(sel, _res())[0] for _ in range(4)] == [2, 2, 2, 2]  # four clean solves are not enough
    assert _step(sel, _res())[0] == 0  # the fifth hands back
    # 3 deadline misses in 10 ticks (never 3 in a row) force L2 until 20 clean ticks
    sel = FallbackSelector(P, CFG)
    for k in range(5):
        lv = _step(sel, _res(), compute_s=0.08 if k % 2 == 0 else 0.001)[0]
    assert lv == 2
    assert all(_step(sel, _res())[0] == 2 for _ in range(19))
    assert _step(sel, _res())[0] == 0


def test_third_failure_leaves_optimiser():
    sel = FallbackSelector(P, CFG)
    shift = _res("fallback_shift", delta=0.05, ax=-0.5)
    for _ in range(2):
        lv, u = _step(sel, shift)
        assert lv == 1 and u == shift.control
    lv, u = _step(sel, _res("fallback_shift", delta=0.05, ax=-0.5))
    assert lv == 2 and u != shift.control


def test_each_failure_kind_reaches_expected_level():
    cases = {
        "exception": ({"result": None}, 1),
        "nan": ({"result": _res(delta=np.nan, ax=np.nan)}, 1),
        "fallback_brake": ({"result": _res("fallback_brake")}, 2),
        "overrun": ({"result": _res(), "compute_s": 0.08}, 1),
        "stale": ({"result": _res(), "traj_age_s": 0.6}, 3),
    }
    got = {k: _step(FallbackSelector(P, CFG), **kw)[0] for k, (kw, _) in cases.items()}
    assert got == {k: want for k, (_, want) in cases.items()}
    for kind, (kw, _) in cases.items():  # whatever the level, the command is finite
        u = _step(FallbackSelector(P, CFG), **kw)[1]
        assert np.isfinite([u.delta, u.ax]).all(), kind


def test_stale_trajectory_goes_to_L3():
    sel = FallbackSelector(P, CFG)
    lv, u = _step(sel, _res(), traj_age_s=0.6)
    assert lv == 3 and u.ax < 0.0
    assert _step(sel, None, traj=None, traj_age_s=None)[0] == 3  # no trajectory at all, optimiser dead


def test_no_route_goes_to_L3b_steering_rate_limited():
    sel = FallbackSelector(P, CFG)
    _step(sel, _res(delta=0.3))
    lv, u = _step(sel, _res(), traj_age_s=0.6, route=None)
    assert lv == 3 and u.ax < 0.0
    assert 0.0 < u.delta < 0.3 and 0.3 - u.delta <= 0.15 + 1e-9


def test_a_stop_scales_with_mu():
    assert a_stop(1.0, CFG) == 4.0
    assert a_stop(0.35, CFG) == pytest.approx(0.7 * 0.35 * G)
    assert a_stop(0.0, CFG) == pytest.approx(0.7 * 0.1 * G)


def test_controlled_stop_flag_forces_level_3():
    sel = FallbackSelector(P, CFG)
    lv, u = _step(sel, _res(ax=1.0), controlled_stop=True)
    assert lv == 3 and u.ax < 1.0
    levels = [_step(sel, _res())[0] for _ in range(5)]
    assert levels == [3, 3, 3, 3, 0]


@pytest.mark.parametrize("mu", [1.0, 0.35])
def test_stop_decel_never_exceeds_a_stop_over_the_episode(mu):
    v, last, axs = 15.0, Control(0.0, 1.5), [1.5]
    x = 0.0
    for _ in range(600):
        u = controlled_stop(_ego(x, 0.0, 0.0, v), ROUTE, last, mu, CFG, P)
        axs.append(u.ax)
        v, x, last = max(v + u.ax * DT, 0.0), x + v * DT, u
    axs = np.array(axs)
    assert v == 0.0 and axs.min() >= -a_stop(mu, CFG) - 1e-9
    assert np.abs(np.diff(axs)).max() / DT <= CFG.jerk_max + 1e-6


@pytest.mark.parametrize("mu", [1.0, 0.35])
def test_stop_jerk_within_limit_through_standstill(mu):
    # plant: first-order lag 0.2 s on the commanded deceleration (LiteSim); jerk = 20-tick change of the measured a
    v, last, a, x, acts = 20.0, Control(0.0, 0.0), 0.0, 0.0, []
    for _ in range(900):
        last = controlled_stop(_ego(x, 0.0, 0.0, v), ROUTE, last, mu, CFG, P)
        a += (last.ax - a) * DT / 0.2
        v, x = max(v + a * DT, 0.0), x + v * DT
        acts.append(a if v > 0 else 0.0)
    acts = np.array(acts)
    assert v == 0.0 and np.abs(acts[20:] - acts[:-20]).max() / (20 * DT) <= CFG.jerk_max
    assert last.ax < 0  # brake still held at standstill


def _bumpless(ctrl, ddelta_max):
    e = _ego(0.0, 0.0, 0.0, 10.0)
    ref = straight_reference(e, 10.0, N=ctrl.cfg.N)
    for _ in range(3):
        ctrl.solve(e, ref, mu=1.0)
    ctrl.notify_applied(Control(0.3, -1.0))  # an L2 episode ended with this steering
    res = ctrl.solve(e, ref, mu=1.0)
    assert abs(res.control.delta - 0.3) <= ddelta_max + 1e-3


def test_notify_applied_bumpless():
    _bumpless(BicycleMPC(P, MPCConfig()), MPCConfig().ddelta_max)
    pytest.importorskip("casadi")
    from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig

    cfg = load_dataclass(NMPCConfig, "configs/mpc/nmpc.yaml")
    _bumpless(BicycleNMPC(P, TyreParams(), cfg, backend="ipopt"), cfg.ddelta_max)


def test_ltv_default_path_unchanged_when_selector_unused():
    FallbackSelector(P, CFG)  # constructing one touches nothing
    ref = json.loads((Path(__file__).parents[1] / "fixtures" / "mpc_legacy_qp_hashes.json").read_text())
    for case, want in zip(legacy_cases(), ref):
        P_, A, q, l, u, ctl = capture(case)
        assert qp_hash(P_, A, q, l, u) == want["hash"]
        assert np.allclose(ctl, want["control"], atol=1e-6)
    # telling the controller what it already applied changes nothing
    e = _ego(0.0, 0.3, 0.0, 10.0)
    a, b = BicycleMPC(P, MPCConfig()), BicycleMPC(P, MPCConfig())
    for _ in range(3):
        a.solve(e, straight_reference(e, 10.0), mu=1.0)
        b.notify_applied(b.solve(e, straight_reference(e, 10.0), mu=1.0).control)
    assert (
        a.solve(e, straight_reference(e, 10.0), mu=1.0).control
        == b.solve(e, straight_reference(e, 10.0), mu=1.0).control
    )


def test_stanley_measures_at_front_axle_in_l2():
    # straight path y=0, CG 0.2 m left of it with a 0.05 rad heading error: the front axle (p.a ahead of the CG)
    # is at y = 0.2 + p.a sin(psi); a point p.L ahead would give a different cross-track
    cfg = FallbackConfig(l2="stanley")
    ego = _ego(0.0, 0.2, 0.05, 10.0)
    sel = FallbackSelector(P, cfg)
    for _ in range(3):
        _, u = _step(sel, _res("fallback_shift"), ego=ego)
    e = 0.2 + P.a * np.sin(0.05)
    want = -0.05 + np.arctan2(-e, 10.0 + 1.0)
    assert u.delta == pytest.approx(want, abs=1e-3)


def _l2_delta(traj, ego, cfg):
    sel = FallbackSelector(P, cfg)
    for _ in range(3):
        _, u = _step(sel, _res("fallback_shift"), ego=ego, traj=traj)
    return u.delta


def test_l2_curvature_feedforward_adds_understeer_term():
    R, v = 100.0, 20.0
    traj = replace(_circle_traj(R), v=np.full(400, v), kappa=np.full(400, 1 / R))
    ego = _ego(0.0, 0.0, 0.0, v)
    k_us = P.m / P.L * (P.b / P.Cf - P.a / P.Cr)
    off = _l2_delta(traj, ego, replace(CFG, l2="stanley", l2_ff=False))
    on = _l2_delta(traj, ego, replace(CFG, l2="stanley"))
    assert on - off == pytest.approx((P.L + k_us * v**2) / R, abs=1e-6)


def test_l2_feedforward_zero_on_straight():
    ego = _ego(0.0, 0.2, 0.05, 10.0)
    stan = replace(CFG, l2="stanley")
    assert _l2_delta(TRAJ, ego, stan) == _l2_delta(TRAJ, ego, replace(stan, l2_ff=False))


def test_lqr_straight_zero_and_pulls_back():
    cfg = replace(CFG, l2="lqr")
    assert _l2_delta(TRAJ, _ego(0.0, 0.0, 0.0, 10.0), cfg) == pytest.approx(0.0, abs=1e-9)
    assert _l2_delta(TRAJ, _ego(0.0, 0.3, 0.0, 10.0), cfg) < -0.005  # left of the path: steer right


def test_lqr_on_circle_steers_the_steady_state_angle():
    R, v = 100.0, 20.0
    traj = replace(_circle_traj(R, step=0.01), v=np.full(400, v), kappa=np.full(400, 1 / R))
    # on the path, with the steady-state body slip and yaw rate, the error feedback is zero: delta = kappa (L + K_us v^2)
    k_us = P.m / P.L * (P.b / P.Cf - P.a / P.Cr)
    beta = P.b / R - P.a * P.m * v**2 / (P.Cr * P.L * R)
    ego = EgoState(0.0, 0.0, 0.0, -beta, v * np.cos(beta), v * np.sin(beta), v / R)
    d = _l2_delta(traj, ego, replace(CFG, l2="lqr"))
    assert d == pytest.approx((P.L + k_us * v**2) / R, abs=0.01)


def test_l2_speed_cap_ramps_down_at_comfort_decel():
    cfg = replace(CFG, l2="lqr", l2_v_cap=8.0, l2_decel=2.0)
    sel = FallbackSelector(P, cfg)
    ego = _ego(0.0, 0.0, 0.0, 20.0)
    for _ in range(3):
        _step(sel, _res("fallback_shift"), ego=ego)
    assert sel.v_lim == pytest.approx(20.0 - 2.0 * 0.05, abs=1e-6)
    for _ in range(300):
        _step(sel, _res("fallback_shift"), ego=ego)
    assert sel.v_lim == 8.0


def test_l2_steering_limited_to_grip():
    R, v, mu = 100.0, 20.0, 0.35  # needs 0.41 g, grip allows 0.9 * 0.35 g
    traj = replace(_circle_traj(R, step=0.01), v=np.full(400, v), kappa=np.full(400, 1 / R))
    sel = FallbackSelector(P, CFG)
    for _ in range(40):
        _, u = sel.step(result=_res("fallback_shift"), compute_s=0.001, traj_age_s=0.0, ego=_ego(0.0, 0.0, 0.0, v),
                        mu_hat=mu, traj=traj, route=ROUTE)  # fmt: skip
    k_us = P.m / P.L * (P.b / P.Cf - P.a / P.Cr)
    assert abs(u.delta) <= 0.9 * mu * G * (P.L + k_us * v**2) / v**2 + 1e-9
