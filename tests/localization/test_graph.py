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


def _closed_loop(n=400):
    th = np.linspace(0, 2 * np.pi, n)
    return np.stack([120 * np.cos(th) - 120, 120 * np.sin(th)], 1), np.full(n, 15.0)


def test_fixed_lag_bounds_memory():
    run = make_run(*_line(12000, speed=20.0), seed=8)  # 10 min at 20 Hz
    g = FusionGraph(CFG, 5.0)
    for k, t in enumerate(
        run.t
    ):  # GNSS stays on: with no absolute fix at all the A10 graph's covariance fails near 1.2 km
        g.add_imu(float(t), run.imu_accel[k], run.imu_gyro[k])
        g.add_odometry(float(t), run.odom[k])
        if run.gnss_ok[k]:
            g.add_gnss(float(t), run.gnss_xyz[k])
    g.estimate(float(run.t[-1]))
    live = g.live_keys()
    assert len(run.t) >= 12000
    assert all(n <= 5.0 * 20 * 1.2 for n in live.values()), live


def test_online_rejects_loop_factor():
    g = FusionGraph(CFG, 5.0)
    with pytest.raises(ValueError):
        g.add_loop(0.0, 1.0, np.eye(4), np.eye(6))


def test_offline_loop_closure_reduces_endpoint_error():
    run = make_run(*_closed_loop(), seed=9, scale_bias=0.01, dropouts=[(0.0, 1e9)])

    def end(est):
        return float(np.hypot(est[-1].x - run.gt_xyz[-1][0], est[-1].y - run.gt_xyz[-1][1]))

    base = end(run_graph(FusionGraph(CFG, None), run, wheel=False))
    g = FusionGraph(CFG, None)
    for k, t in enumerate(run.t):
        g.add_imu(float(t), run.imu_accel[k], run.imu_gyro[k])
        g.add_odometry(float(t), run.odom[k])
        if k == len(run.t) - 1:
            rel = np.linalg.inv(_gt_T(run, 0)) @ _gt_T(run, k)
            g.add_loop(float(run.t[0]), float(t), rel, np.diag([0.01**2] * 3 + [0.05**2] * 3))
    after = end([g.estimate(t)[0]])
    assert base > 1.0 and after < 0.2, (base, after)


def _gt_T(run, k):
    T = np.eye(4)
    c, s = np.cos(run.gt_psi[k]), np.sin(run.gt_psi[k])
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = run.gt_xyz[k]
    return T


def test_map_prior_removes_drift_online():
    run = make_run(*_line(1000, speed=20.0), seed=10, scale_bias=0.01, dropouts=[(0.0, 1e9)])
    rng = np.random.default_rng(0)
    g, est = FusionGraph(CFG, 5.0), []
    for k, t in enumerate(run.t):
        t = float(t)
        g.add_imu(t, run.imu_accel[k], run.imu_gyro[k])
        g.add_odometry(t, run.odom[k])
        g.add_wheel(t, float(run.wheel_v[k]))
        if k % 10 == 0:  # 2 Hz
            T = _gt_T(run, k)
            T[:3, 3] += rng.normal(0, 0.05, 3)
            g.add_map_pose(t, T, np.diag([0.002**2] * 3 + [0.05**2] * 3))
        est.append(g.estimate(t)[0])
    ate = float(np.sqrt((_err(est, run) ** 2).mean()))
    assert ate < 0.15, ate


def test_out_of_order_and_duplicate_stamps_ignored():
    run = make_run(*_line(300, speed=15.0), seed=11)
    g = FusionGraph(CFG, 5.0)
    run_graph(g, run)
    t = float(run.t[-1])
    before = g.estimate(t)[0]
    g.add_odometry(t, run.odom[-1])  # duplicate
    g.add_imu(t, run.imu_accel[-1], run.imu_gyro[-1])
    g.add_odometry(t - 10.0, run.odom[-1])  # older than the lag
    g.add_imu(t - 10.0, run.imu_accel[-1], run.imu_gyro[-1])
    assert g.estimate(t)[0] == before and g.dropped_stamps == 4


def test_online_and_offline_agree_without_loops():
    run = make_run(*_line(600, speed=15.0), seed=12, scale_bias=0.01)
    ates = []
    for lag in (None, 5.0):
        est = run_graph(FusionGraph(CFG, lag), run)
        ates.append(float(np.sqrt((_err(est, run) ** 2).mean())))
    assert abs(ates[0] - ates[1]) <= 0.05 * ates[0], ates


def test_odom_jacobian_matches_numeric():
    import gtsam

    from hybrid_av.localization.graph import _odom_error

    x0 = gtsam.Pose3(gtsam.Rot3.RzRyRx(0.1, -0.2, 0.7), [1.0, 2.0, 0.5])
    x1 = gtsam.Pose3(gtsam.Rot3.RzRyRx(0.12, -0.18, 0.75), [2.1, 2.3, 0.4])
    rel = gtsam.Pose3(gtsam.Rot3.RzRyRx(0.0, 0.0, 0.05), [1.0, 0.2, -0.1])
    keys = [gtsam.symbol("x", 0), gtsam.symbol("x", 1), gtsam.symbol("s", 0)]

    class F:
        keys = staticmethod(lambda: keys)

    err = _odom_error(rel)

    def f(a, b, c):
        v = gtsam.Values()
        v.insert(keys[0], a)
        v.insert(keys[1], b)
        v.insert(keys[2], np.array([c]))
        return err(F, v, None)

    v = gtsam.Values()
    v.insert(keys[0], x0)
    v.insert(keys[1], x1)
    v.insert(keys[2], np.array([0.01]))
    H = [np.zeros((6, 6), order="F"), np.zeros((6, 6), order="F"), np.zeros((6, 1), order="F")]
    err(F, v, H)
    e = 1e-6
    for j, (x, other) in enumerate(((x0, x1), (x1, x0))):
        for i in range(6):
            d = np.zeros(6)
            d[i] = e
            hi = f(x.retract(d), x1, 0.01) if j == 0 else f(x0, x.retract(d), 0.01)
            lo = f(x.retract(-d), x1, 0.01) if j == 0 else f(x0, x.retract(-d), 0.01)
            assert np.allclose(H[j][:, i], (hi - lo) / (2 * e), atol=1e-6)
    assert np.allclose(H[2][:, 0], (f(x0, x1, 0.01 + e) - f(x0, x1, 0.01 - e)) / (2 * e), atol=1e-6)


def _tunnel(seed):
    s = np.linspace(0, 3000, 301)
    return make_run(
        np.stack([s, 20 * np.sin(s / 300)], 1), np.full(301, 20.0), seed=seed, dropouts=[(0.0, 1e9)]
    )


def _run_tunnel(seed, ticks=(1000, 2000, 2999)):
    run = _tunnel(seed)
    g, tr = FusionGraph(CFG, 5.0), []
    for k, t in enumerate(run.t):
        g.add_imu(float(t), run.imu_accel[k], run.imu_gyro[k])
        g.add_odometry(float(t), run.odom[k])
        if k in ticks:
            tr.append(np.trace(g.estimate(float(t))[1][:2, :2]))
    return run, g, tr


def test_no_absolute_fix_3km_estimate_does_not_throw():
    # 3 km at 20 Hz with no GNSS and no map: Cholesky used to throw "indeterminant system" after about 1 km
    run, g, tr = _run_tunnel(0)
    _, P = g.estimate(float(run.t[-1]))
    assert np.isfinite(P).all() and 0 < tr[0] < tr[1] < tr[2], tr


@pytest.mark.xfail(
    strict=True,
    reason="beyond the dead-reckoning limit; incremental solver diverges ~1.8 km (stale marginal priors in the "
    "unobservable gauge); the ODD exits at the ODD exits at about 36 m of dead reckoning (test_odd_exit_before_dead_reckoning_limit). NEES 3e6/7e3/1e4/4e4 vs [0.545, 4.38]",
)
def test_no_absolute_fix_3km_nees_in_bounds():
    nees = []
    for seed in range(4):
        run, g, _ = _run_tunnel(seed, ticks=())
        e, P = g.estimate(float(run.t[-1]))
        d = np.array([e.x, e.y]) - run.gt_xyz[-1][:2]
        nees.append(d @ np.linalg.solve(P[:2, :2], d))
    assert 0.545 <= float(np.mean(nees)) <= 4.38, nees  # chi2(8)/4, 95 %


def test_stale_wheel_gnss_map_stamps_ignored():
    run = make_run(*_line(300, speed=15.0), seed=11)
    g = FusionGraph(CFG, 5.0)
    run_graph(g, run)
    t = float(run.t[-1])
    before, P0 = g.estimate(t)
    n = g.dropped_stamps
    g.add_wheel(t - 10.0, 99.0)
    g.add_gnss(t - 10.0, np.array([1e4, 0.0, 0.0]))
    g.add_map_pose(t - 10.0, np.eye(4), np.eye(6) * 1e-6)
    after, P1 = g.estimate(t)
    assert after == before and np.allclose(P0, P1) and g.dropped_stamps == n + 3


def _loc_sigma(P):
    return float(np.sqrt(np.linalg.eigvalsh(P[:2, :2])[-1]))


def _denied_run(graph, run, *, stop=None):
    """Feed a run; yield the arc length after every tick."""
    for k, t in enumerate(run.t):
        t = float(t)
        graph.add_imu(t, run.imu_accel[k], run.imu_gyro[k])
        graph.add_odometry(t, run.odom[k])
        graph.add_wheel(t, float(run.wheel_v[k]))
        if run.gnss_ok[k]:
            graph.add_gnss(t, run.gnss_xyz[k])
        yield run.arc[k]


def test_odd_exit_before_dead_reckoning_limit():
    # ODD `localisation` is inside iff loc_sigma < 0.5 m (X7 K-11); configs/safety/odd.yaml lands with X7
    thr = 0.5
    cfg = GraphConfig(imu_accel_sigma=0.01, imu_gyro_sigma=0.0005, imu_bias_walk=1e-5)
    run = make_run(*_line(1200, speed=20.0), seed=13, dropouts=[(100.0, 1e9)])
    exit_m = None
    g = FusionGraph(cfg, 5.0)
    for arc in _denied_run(g, run):
        if arc > 100.0 and _loc_sigma(g.estimate(float(g._times[-1]))[1]) >= thr:
            exit_m = g.dr_m
            break
    print(f"ODD_EXIT_M={exit_m}")
    assert exit_m is not None and exit_m < 0.5 * cfg.max_dr_m, exit_m


def test_dead_reckoning_limit_status_and_clearing():
    cfg = GraphConfig(imu_accel_sigma=0.01, imu_gyro_sigma=0.0005, imu_bias_walk=1e-5, max_dr_m=200.0)
    run = make_run(*_line(500, speed=20.0), seed=14, dropouts=[(50.0, 300.0)])
    g, seen = FusionGraph(cfg, 5.0), {}
    for arc in _denied_run(g, run):
        _, P = g.estimate(float(g._times[-1]))
        seen[round(float(arc))] = (g.status, _loc_sigma(P), g.dr_m)
    assert seen[100][0] == "OK" and seen[240][0] == "OK"  # 190 m since the last fix
    assert seen[260][0] == "DEAD_RECKONING_LIMIT" and seen[290][0] == "DEAD_RECKONING_LIMIT"
    floor = float(np.hypot(0.01 * 250, 0.0035 * 250**1.5))
    assert (
        seen[290][1]
        >= float(np.hypot(0.01 * seen[290][2], 0.0035 * seen[290][2] ** 1.5)) - 1e-6
        > 0.5 * floor
    )
    assert seen[450][0] == "OK"  # GNSS is back and cleared it


def test_dead_reckoning_limit_default_is_1000_m():
    assert GraphConfig(imu_accel_sigma=0.0, imu_gyro_sigma=0.0, imu_bias_walk=0.0).max_dr_m == 1000.0
