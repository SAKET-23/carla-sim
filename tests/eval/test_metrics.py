import numpy as np

from hybrid_av.eval.metrics import (
    cross_track_rmse,
    heading_rmse_deg,
    max_lat_accel_ratio,
    saturation_fraction,
    solve_time_percentiles,
    steering_jerk_rms,
)


def test_steering_jerk_sine():
    t = np.arange(0, 20, 0.05)
    d = 0.1 * np.sin(2 * t)
    assert abs(steering_jerk_rms(d, 0.05) - 0.8 / np.sqrt(2)) / (0.8 / np.sqrt(2)) < 0.02


def test_simple_metrics():
    assert cross_track_rmse(np.array([3.0, -4.0])) == np.sqrt(12.5)
    assert abs(heading_rmse_deg(np.radians(np.array([2.0, -2.0]))) - 2.0) < 1e-12
    assert max_lat_accel_ratio(np.array([10.0, 20.0]), np.array([0.1, -0.2]), np.array([1.0, 0.5])) == 4.0 / (
        0.5 * 9.81
    )
    p = solve_time_percentiles(np.arange(1.0, 101.0))
    assert set(p) == {"p50", "p99"} and abs(p["p50"] - 50.5) < 1e-9


def _obj(i, x, y, vx, vy):
    from hybrid_av.types import ObjectClass, ObjectState

    return ObjectState(i, ObjectClass.CAR, x, y, 0.0, 0.0, 4.0, 2.0, 1.5, vx, vy)


def test_track_velocity_rmse_hand_computed():
    from hybrid_av.eval.metrics import track_velocity_rmse

    gt = [[_obj(1, 0, 0, 3, 0), _obj(2, 20, 0, 0, 0)]]
    # frame has: matched moving (error 1), matched static (error 2, excluded when moving_only),
    # a track 5 m from any gt (gated out)
    tr = [[_obj(9, 0.5, 0, 4, 0), _obj(8, 20, 0.5, 0, 2), _obj(7, 40, 40, 9, 9)]]
    assert track_velocity_rmse(tr, gt) == 1.0
    assert abs(track_velocity_rmse(tr, gt, moving_only=False) - np.sqrt((1 + 4) / 2)) < 1e-12


def test_track_velocity_rmse_range_and_empty():
    from hybrid_av.eval.metrics import track_velocity_rmse

    gt = [[_obj(1, 60, 0, 3, 0)]]
    tr = [[_obj(9, 60, 0, 4, 0)]]
    assert np.isnan(track_velocity_rmse(tr, gt, ego_xy=[(0.0, 0.0)]))  # 60 m > 50 m: nothing matched
    assert track_velocity_rmse(tr, gt, ego_xy=[(20.0, 0.0)]) == 1.0


def test_perception_latency_joins_by_stamp():
    from hybrid_av.eval.metrics import perception_latency

    lidar = {1.0: 10.000, 2.0: 10.100, 3.0: 10.200}  # sim stamp -> wall s
    out = {1.0: 10.010, 2.0: 10.130, 4.0: 11.0}  # stamp 4.0 has no lidar frame: ignored
    r = perception_latency(lidar, out)
    assert abs(r["p50"] - 20.0) < 1e-6 and r["n"] == 2
    assert abs(r["p95"] - (10 + 0.95 * 20)) < 1e-6
    assert abs(r["p99"] - (10 + 0.99 * 20)) < 1e-6


def test_saturation_fraction_counts_clipped_steps():
    z = np.zeros((10, 24), np.float32)
    z[:3, 5] = -1.0
    z[3, 5] = 1.0
    assert saturation_fraction(z, 5) == 0.4 and saturation_fraction(z[:0], 5) == 0.0


def test_max_sideslip_deg_masked_and_floors_vx():
    from hybrid_av.eval.metrics import max_sideslip_deg

    vx, vy = np.array([10.0, 10.0, 0.2]), np.array([10.0, 1.0, 2.0])
    assert (
        abs(max_sideslip_deg(vx, vy, np.array([False, True, False])) - np.degrees(np.arctan2(1, 10))) < 1e-9
    )
    assert (
        abs(max_sideslip_deg(vx, vy, np.array([False, False, True])) - np.degrees(np.arctan2(2, 1.0))) < 1e-9
    )
    assert max_sideslip_deg(vx, vy, np.zeros(3, bool)) == 0.0


def _trace(vy_peak, infraction=0):
    from hybrid_av.sim.base import FrictionZone

    s = np.arange(0.0, 100.0)
    vy = np.where((s >= 40) & (s <= 50), vy_peak, 0.0)
    return {
        "route_s": s,
        "vx": np.full(100, 8.0),
        "vy": vy,
        "infraction": np.full(100, infraction),
    }, FrictionZone(20.0, 89.0, 0.35)


def test_a4_stable():
    from hybrid_av.eval.metrics import a4_stable

    assert a4_stable(*_trace(1.0))  # 7.1 deg
    assert not a4_stable(*_trace(2.0))  # 14 deg
    assert not a4_stable(*_trace(1.0, infraction=2))  # collision_vehicle
    assert not a4_stable(*_trace(1.0), route_completion=0.9)
    t, z = _trace(2.0)
    t["vy"][:20] = 9.0  # sliding before the zone does not count
    t["vy"][40:51] = 1.0
    assert a4_stable(t, z)
