"""metrics_per_tick.csv rows and the metrics.json summary: the one place on-screen numbers are computed."""

import numpy as np

from hybrid_av.eval.driving_score import driving_score
from hybrid_av.eval.metrics import cross_track_rmse, heading_rmse_deg, solve_time_percentiles
from hybrid_av.eval.runner import INFRACTION_KEYS
from hybrid_av.viz.evidence.metrics import CLASSES, SURROUND_CAMS, bar_met

_G = 9.81
TTC_CAP = 10.0  # s: shown as "10.0" when the nearest object is not closing or farther than that


def closing_ttc(dx, dy, ovx, ovy, vx, vy, cap: float = TTC_CAP) -> float:
    """Time to collision with the nearest object from its range and closing speed (all in the ego frame: object position
    and velocity, ego velocity); `cap` when it is not closing. The stack's own lead-TTC feature saturates at 10 s."""
    d = float(np.hypot(dx, dy))
    if not np.isfinite(d) or d < 1e-6:
        return cap if not np.isfinite(d) else 0.0
    closing = -((dx * (ovx - vx)) + (dy * (ovy - vy))) / d
    return min(cap, d / closing) if closing > 1e-3 else cap


def per_tick_rows(frames, percep, trace, dt, route_length, speed_limit) -> list[dict]:
    """One row per recorded tick. `trace` is run_episode's trace (row k = tick k); `speed_limit` a float or per-row array."""
    tr = trace or {}
    n_tr = len(tr["vx"]) if "vx" in tr else 0
    inf, pos_sq = dict.fromkeys(INFRACTION_KEYS, 0), []
    rows = []
    for fr in frames:
        k = fr["tick"]
        r = {"tick": k, "sim_time": float(fr["sim_time"])}
        if k < n_tr:
            code = int(tr["infraction"][k])
            if code:
                inf[INFRACTION_KEYS[code - 1]] += 1
            lim = speed_limit[k] if np.ndim(speed_limit) else speed_limit
            steer, ax = tr["steer"], tr["ax"]
            comp = min(1.0, float(tr["route_s"][k]) / route_length) if route_length else np.nan
            r.update(
                speed=float(tr["vx"][k]), speed_limit=float(lim) if lim is not None else np.nan,
                cross_track=float(tr["cross_track"][k]), heading_err=float(tr["heading_err"][k]),
                steer=float(steer[k]), steer_rate=(steer[k] - steer[k - 1]) / dt if k else 0.0,
                throttle=float(tr["throttle"][k]), brake=float(tr["brake"][k]), ax=float(ax[k]),
                jerk=(ax[k] - ax[k - 1]) / dt if k else 0.0, solve_ms=float(tr["solve_ms"][k]), mpc_status=float(tr["mpc_status"][k]) if "mpc_status" in tr else np.nan,  # traces from bags have none
                mu_est=float(tr["mu_est"][k]), slack=float(tr["slack_f"][k]), ttc_min=float(tr["ttc_min"][k]),
                nearest_obj_m=float(np.hypot(tr["obj_dx"][k], tr["obj_dy"][k])), infraction=code,
                ttc_closing=closing_ttc(tr["obj_dx"][k], tr["obj_dy"][k], tr["obj_vx"][k], tr["obj_vy"][k], tr["vx"][k], tr["vy"][k]) if "obj_vx" in tr else np.nan,
                decel_used=max(-float(ax[k]), 0.0), decel_avail=float(tr["mu_true"][k]) * _G,
                route_completion=comp,
                driving_score=driving_score(comp, {**inf, "off_road_m": 0}, route_length) if route_length else np.nan,
            )  # fmt: skip
        p = percep.get(k, {})
        if "pos_err" in p:
            pos_sq.append(p["pos_err"] ** 2)
        r.update(p)
        r["ate"] = float(np.sqrt(np.mean(pos_sq))) if pos_sq else np.nan
        rows.append(r)
    return rows


def _nanmin(a: np.ndarray) -> float:
    return float(np.min(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")


def summarize(col, n: int, bars: dict) -> dict:
    """Summary of the first `n` ticks; `col(name)` gives that metric column (NaN array if absent). Same code for
    metrics.json (all ticks) and the running numbers the compositor draws (ticks so far)."""
    out: dict = {"ticks": n}
    if np.isfinite(col("cross_track")).any():
        out.update(
            cross_track_rmse=cross_track_rmse(col("cross_track")), heading_rmse_deg=heading_rmse_deg(col("heading_err")),
            mean_speed=float(np.nanmean(col("speed"))), min_ttc=_nanmin(col("ttc_closing")), min_ttc_stack=_nanmin(col("ttc_min")),
            min_nearest_obj_m=_nanmin(col("nearest_obj_m")), route_completion=float(col("route_completion")[-1]),
            driving_score=float(col("driving_score")[-1]), infraction_ticks=int(np.nansum(col("infraction") > 0)),
            **{f"solve_ms_{k}": v for k, v in solve_time_percentiles(col("solve_ms")[col("mpc_status") != 4]).items()},
        )  # fmt: skip
    if np.isfinite(col("tp")).any():
        out.update({k: int(np.nansum(col(k))) for k in ("tp", "fp", "fn")})
    ious = np.column_stack([col(f"iou_{c}") for c in CLASSES])
    seen = np.isfinite(ious).any(axis=1)  # ticks with at least one class present
    if seen.any():
        out["bev_iou"] = float(np.mean(np.nanmean(ious[seen], axis=1)))
    for i, c in enumerate(CLASSES):
        if np.isfinite(ious[:, i]).any():
            out[f"bev_iou_{c}"] = float(np.nanmean(ious[:, i]))
    for g in ("road", "sidewalk"):
        if np.isfinite(col(f"iou_{g}")).any():
            out[f"bev_iou_{g}"] = float(np.nanmean(col(f"iou_{g}")))
    seg = {
        c: float(np.nanmean(col(f"seg_miou_{c}")))
        for c in SURROUND_CAMS
        if np.isfinite(col(f"seg_miou_{c}")).any()
    }
    if seg:
        out.update({f"seg_miou_{c}": v for c, v in seg.items()}, seg_miou=float(np.mean(list(seg.values()))))
    if np.isfinite(col("ate")).any():
        out["ate"] = float(col("ate")[-1])
    for name, bar in bars.items():
        if name in out:
            out[f"{name}_met"] = bar_met(out[name], bar)
    return out
