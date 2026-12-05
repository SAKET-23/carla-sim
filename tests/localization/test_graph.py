import numpy as np
import pytest

pytest.importorskip("gtsam", reason="gtsam not installed (slam extra)")

from hybrid_av.eval.synthetic_nav import make_run, run_graph
from hybrid_av.localization.graph import FusionGraph, GraphConfig

CFG = GraphConfig(imu_accel_sigma=0.01, imu_gyro_sigma=0.0005, imu_bias_walk=1e-5)


def _line(length, speed=40.0):
    s = np.linspace(0, length, int(length / 10) + 1)
    return np.stack([s, 20 * np.sin(s / 300)], 1), np.full(len(s), speed)


def _err(est, run):
    return np.array([np.hypot(e.x - g[0], e.y - g[1]) for e, g in zip(est, run.gt_xyz)])


def test_gnss_corrects_drift():
    run = make_run(*_line(2000), seed=1, scale_bias=0.01)
    est = run_graph(FusionGraph(CFG, None), run)
    ate = float(np.sqrt((_err(est, run) ** 2).mean()))
    assert ate <= 1.0, ate


def test_dropout_bridged():
    run = make_run(*_line(1000), seed=2, scale_bias=0.01, dropouts=[(400.0, 700.0)])
    est = run_graph(FusionGraph(CFG, None), run)
    inside = (run.arc >= 400) & (run.arc < 700)
    e = _err(est, run)[inside]
    # odometry-only drift over the same span: relative-displacement error of the dead-reckoned odometry
    i, j = np.flatnonzero(inside)[[0, -1]]
    pos = _dead_reckon(run)
    drift = np.linalg.norm((pos[j] - pos[i]) - (run.gt_xyz[j] - run.gt_xyz[i]))
    assert drift > 2.0  # 1 % of 300 m
    assert e.max() < drift, (e.max(), drift)


def _dead_reckon(run):
    T = [run.odom[0]]
    for k in range(1, len(run.t)):
        T.append(T[-1] @ run.odom[k])
    return np.array([t[:3, 3] for t in T])


def test_gnss_reentry_after_dropout():
    # GNSS present for the first 30 m (too short to learn the scale), then a 1 km dropout: 2.5 % scale error
    # accumulates about 25 m
    run = make_run(*_line(1400, speed=20.0), seed=3, scale_bias=0.025, dropouts=[(30.0, 1030.0)])
    est = run_graph(FusionGraph(CFG, None), run, wheel=False)
    first = int(np.flatnonzero(run.gnss_ok & (run.arc >= 1030))[0])
    before = _err(est, run)[first - 1]
    assert before > 15.0, before  # the causal estimate had drifted when the fix returned
    k2 = int(np.searchsorted(run.t, run.t[first] + 2.0))
    assert _err(est, run)[k2] < 3.0


def test_biased_fix_after_dropout_not_gaussian():
    # odometry and wheel are good, but the returning fixes carry a steady 15 m bias along the heading. Along track
    # the pose sigma stays under 1 m (the wheel fixes the scale), so the fix is outside the gate: Huber. A 15 m
    # lateral bias is not testable: after 1 km the gyro-bias heading uncertainty gives about 16 m lateral sigma.
    run = make_run(*_line(1600, speed=40.0), seed=5, dropouts=[(200.0, 1200.0)])
    back = run.arc >= 1200
    run.gnss_xyz[back] += 15.0 * np.stack(
        [np.cos(run.gt_psi[back]), np.sin(run.gt_psi[back]), 0 * run.gt_psi[back]], 1
    )
    est = run_graph(FusionGraph(CFG, None), run)
    first = int(np.flatnonzero(run.gnss_ok & back)[0])
    k2 = int(np.searchsorted(run.t, run.t[first] + 2.0))
    assert _err(est, run)[k2] < 7.5, _err(est, run)[
        k2
    ]  # a Gaussian fix would pull it most of the way to 15 m


def test_gnss_jump_with_small_covariance_downweighted():
    run = make_run(*_line(600), seed=4)
    k = len(run.t) // 2
    k -= k % 2  # a tick with a fix
    run.gnss_xyz[k] += np.array([20.0, 0.0, 0.0])
    est = run_graph(FusionGraph(CFG, None), run)
    base = run_graph(FusionGraph(CFG, None), make_run(*_line(600), seed=4))
    assert np.hypot(est[k].x - base[k].x, est[k].y - base[k].y) < 1.0


def test_imu_preintegration_constant_turn():
    # circle at 0.2 rad/s for 5 s, 20 Hz, no GNSS: heading from the gyro and the odometry rotation
    th = np.linspace(0, 0.2 * 5.0, 101)
    r = 10.0 / 0.2  # 10 m/s
    path = np.stack([r * np.sin(th), r * (1 - np.cos(th))], 1)
    run = make_run(path, np.full(len(th), 10.0), seed=5, dropouts=[(0.0, 1e9)])
    est = run_graph(FusionGraph(CFG, None), run, wheel=False)
    assert abs(est[-1].psi - run.gt_psi[-1]) < 0.01
    assert abs(est[-1].r - 0.2) < 0.02


@pytest.mark.parametrize("dropout", [(), [(30.0, 1e9)]], ids=["gnss", "dropout"])
def test_nees_in_bounds(dropout):
    nees = []
    for seed in range(50):
        run = make_run(*_line(120, speed=15.0), seed=seed, dropouts=dropout)
        g = FusionGraph(CFG, None)
        est = run_graph(g, run)
        _, P = g.estimate(run.t[-1])
        d = np.array([est[-1].x, est[-1].y]) - run.gt_xyz[-1][:2]
        nees.append(d @ np.linalg.solve(P[:2, :2], d))
    m = float(np.mean(nees))
    assert 1.48 <= m <= 2.59, m


def test_graph_yaw_unwrapped_across_pi():
    th = np.linspace(0, 2 * np.pi, 201)
    r = 40.0
    # start heading 179.97 deg: a CCW circle whose tangent starts pointing along -x
    ang = th + np.pi / 2
    path = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    run = make_run(path, np.full(len(th), 8.0), seed=6)
    est = run_graph(FusionGraph(CFG, None), run)
    psi = np.array([e.psi for e in est])
    assert np.abs(np.diff(psi)).max() < 0.5
    assert abs(psi[-1] - psi[0]) > 5.0  # a full lap, unwrapped


def test_fixed_lag_not_in_a10():
    with pytest.raises(NotImplementedError):
        FusionGraph(CFG, 5.0)
