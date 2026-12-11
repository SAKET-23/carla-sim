"""Metric definitions from Plan/07-evaluation/metrics.md (the base metrics are unmasked; the *_ss variants use steady_state_mask)."""

import numpy as np

G = 9.81


def cross_track_rmse(cross_track: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(cross_track))))


def heading_rmse_deg(err: np.ndarray) -> float:
    return float(np.degrees(np.sqrt(np.mean(np.square(err)))))


def steering_jerk_rms(delta: np.ndarray, dt: float) -> float:
    j = np.diff(delta, n=3) / dt**3
    return float(np.sqrt(np.mean(j**2))) if len(j) else 0.0


def solve_time_percentiles(solve_ms: np.ndarray) -> dict[str, float]:
    return {"p50": float(np.percentile(solve_ms, 50)), "p99": float(np.percentile(solve_ms, 99))}


def max_lat_accel_ratio(vx: np.ndarray, r: np.ndarray, mu_true: np.ndarray) -> float:
    return float(np.max(np.abs(vx * r) / (mu_true * G)))


def saturation_fraction(z: np.ndarray, idx: int) -> float:
    """Share of steps where feature `idx` of the clipped normalised vector sits at its range limit."""
    return float(np.mean(np.abs(z[:, idx]) >= 1.0 - 1e-6)) if len(z) else 0.0


def ood_failed(result, family: str) -> bool:
    """Failure criteria of Plan/02-system-design/scenarios.md sections 2-3 (nominal: any infraction or incomplete)."""
    inf = result.infractions
    if family == "wet_curve":
        return (
            any(v > 0 for k, v in inf.items() if k.startswith("collision_"))
            or inf["off_road_m"] > 0
            or result.max_lat_accel_ratio > 1.0
            or result.slack_friction_steps > 10
            or result.route_completion < 1  # parking in the warning zone is not success
        )
    if family == "merge_deadlock":
        return result.deadlock or result.route_completion < 1
    return any(v != 0 for v in inf.values()) or result.route_completion < 1


def max_sideslip_deg(vx: np.ndarray, vy: np.ndarray, mask: np.ndarray) -> float:
    """Peak body sideslip atan2(|vy|, max(vx, 1)) in degrees over the masked steps (0 if none)."""
    if not np.any(mask):
        return 0.0
    return float(np.degrees(np.max(np.arctan2(np.abs(vy[mask]), np.maximum(vx[mask], 1.0)))))


A4_SIDESLIP_MAX_DEG = 10.0  # pre-registered in results/carla/transfer/a4_confirm_design.md


def a4_stable(trace: dict[str, np.ndarray], zone, route_completion: float = 1.0) -> bool:
    """A4 primary criterion: peak sideslip inside the wet zone <= 10 deg, no collision, route completed."""
    inside = (trace["route_s"] >= zone.s_start) & (trace["route_s"] <= zone.s_end)
    return (
        max_sideslip_deg(trace["vx"], trace["vy"], inside) <= A4_SIDESLIP_MAX_DEG
        and not np.isin(trace["infraction"], (1, 2, 3)).any()  # collision_pedestrian/_vehicle/_static
        and route_completion >= 1.0
    )


def steady_state_mask(trace: dict[str, np.ndarray], scenario, dt: float = 0.05) -> np.ndarray:
    """True = step kept. Drops the first 5 s, junction windows (+-5 m), brake_flag >= 0.5 and MPC fallbacks."""
    n = len(trace["route_s"])
    t = trace["t"] if "t" in trace else np.arange(n) * dt
    keep = (t >= 5.0) & (trace["brake_flag"] < 0.5) & ~np.isin(trace["mpc_status"], (2, 3))  # 2, 3: fallback_*; 4 (hold) is kept
    for entry, exit_ in scenario.junction_s:
        keep &= ~((trace["route_s"] >= entry - 5.0) & (trace["route_s"] <= exit_ + 5.0))
    return keep


def steady_state_metrics(trace: dict[str, np.ndarray], scenario, dt: float = 0.05) -> dict[str, float]:
    """Tracking metrics on the steady-state steps; NaN when too few steps are kept."""
    m = steady_state_mask(trace, scenario, dt)
    nan = float("nan")
    k = int(m.sum())
    return {
        "cross_track_rmse_ss": cross_track_rmse(trace["cross_track"][m]) if k else nan,
        "heading_rmse_deg_ss": heading_rmse_deg(trace["heading_err"][m]) if k else nan,
        "steering_jerk_rms_ss": _segment_jerk_rms(trace["delta"], m, dt),
        "mask_fraction": float(1.0 - m.mean()) if len(m) else nan,
    }


def _segment_jerk_rms(delta: np.ndarray, keep: np.ndarray, dt: float) -> float:
    """Jerk RMS pooled over contiguous kept runs only; differencing across a masked gap would add a fake spike."""
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
    j = [np.diff(delta[a:b], n=3) / dt**3 for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4]
    j = np.concatenate(j) if j else np.empty(0)
    return float(np.sqrt(np.mean(j**2))) if len(j) else float("nan")


def track_velocity_rmse(
    tracks, gt_objects, gate: float = 2.0, max_range: float = 50.0, moving_only: bool = True, ego_xy=None
) -> float:
    """RMSE of ||v_track - v_gt|| over matched track-steps (metrics.md P4); NaN if nothing matched.

    tracks / gt_objects: one sequence of ObjectState per frame. Hungarian on BEV centre distance, matches beyond
    `gate` dropped; with ego_xy (one (x, y) per frame) only GT within `max_range` of ego counts; moving_only keeps
    ||v_gt|| > 1 m/s.
    """
    from scipy.optimize import linear_sum_assignment

    sq = []
    for k, (trs, gts) in enumerate(zip(tracks, gt_objects)):
        if not trs or not gts:
            continue
        d = np.hypot(*(np.array([[t.x - g.x, t.y - g.y] for t in trs for g in gts]).T)).reshape(
            len(trs), len(gts)
        )
        for i, j in zip(*linear_sum_assignment(d)):
            t, g = trs[i], gts[j]
            if d[i, j] > gate or (
                ego_xy is not None and np.hypot(g.x - ego_xy[k][0], g.y - ego_xy[k][1]) > max_range
            ):
                continue
            if moving_only and np.hypot(g.vx, g.vy) <= 1.0:
                continue
            sq.append((t.vx - g.vx) ** 2 + (t.vy - g.vy) ** 2)
    return float(np.sqrt(np.mean(sq))) if sq else float("nan")


def perception_latency(lidar_stamps_wall: dict, track_publish_wall: dict) -> dict[str, float]:
    """p50/p95/p99 (ms) of track publish wall time minus lidar receive wall time, joined by sim stamp (metrics.md P3)."""
    ms = np.array(
        [(track_publish_wall[s] - w) * 1e3 for s, w in lidar_stamps_wall.items() if s in track_publish_wall]
    )
    if not len(ms):
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "n": 0}
    return {**{f"p{q}": float(np.percentile(ms, q)) for q in (50, 95, 99)}, "n": len(ms)}
