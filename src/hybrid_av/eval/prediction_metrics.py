"""Prediction metrics: ADE/FDE, minADE/minFDE, miss rate, calibration, planner false negatives."""

import numpy as np


def _idx(h: float, dt: float) -> int:
    return round(h / dt)


def ade_fde(pred, gt, horizons=(1.0, 2.0, 3.0), dt=0.1) -> dict:
    """pred, gt: (N, T, 2), sample 0 at t = 0. ADE averages steps 1..horizon, FDE is the last."""
    d = np.linalg.norm(np.asarray(pred) - np.asarray(gt), axis=-1)
    return {
        h: {"ade": float(d[:, 1 : _idx(h, dt) + 1].mean()), "fde": float(d[:, _idx(h, dt)].mean())}
        for h in horizons
    }


def min_ade_fde(pred, gt, horizons=(1.0, 2.0, 3.0), dt=0.1) -> dict:
    """pred (N, K, T, 2) modes, gt (N, T, 2). Best mode chosen per object and horizon."""
    d = np.linalg.norm(np.asarray(pred) - np.asarray(gt)[:, None], axis=-1)
    return {
        h: {
            "ade": float(d[:, :, 1 : _idx(h, dt) + 1].mean(-1).min(1).mean()),
            "fde": float(d[:, :, _idx(h, dt)].min(1).mean()),
        }
        for h in horizons
    }


def miss_rate(pred, gt, thresh_m=2.0, horizon=3.0, dt=0.1) -> float:
    d = np.linalg.norm(
        np.asarray(pred)[:, :, _idx(horizon, dt)] - np.asarray(gt)[:, None, _idx(horizon, dt)], axis=-1
    )
    return float(np.mean(d.min(1) > thresh_m))


def calibration(p, outcome, bins=10, eps=1e-12) -> dict:
    """Binary event probabilities p against outcomes: NLL, Brier and reliability bins."""
    p, y = np.asarray(p, float), np.asarray(outcome, float)
    pc = np.clip(p, eps, 1 - eps)
    b = np.minimum((p * bins).astype(int), bins - 1)
    rel = [
        {"mean_p": float(p[b == k].mean()), "freq": float(y[b == k].mean()), "n": int((b == k).sum())}
        for k in range(bins)
        if (b == k).any()
    ]
    return {
        "nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "brier": float(np.mean((p - y) ** 2)),
        "bins": rel,
    }


def planner_false_negative(ego_traj, preds, gt_futures, p_min=0.15, r_conflict=2.0) -> dict:
    """p_min = MPCConfig.spec_prob_min. preds: per object a list of (prob, (T, 2) traj); a conflict is
    a point within r_conflict of ego at the same step. False negative: real conflict with no hypothesis
    of prob >= p_min conflicting; false alarm: no real conflict but one is flagged."""
    ego = np.asarray(ego_traj)
    hits = lambda tr: bool((np.linalg.norm(ego - np.asarray(tr), axis=-1) < r_conflict).any())
    truth = [hits(g) for g in gt_futures]
    flag = [any(p >= p_min and hits(tr) for p, tr in hs) for hs in preds]
    pos, neg = sum(truth), len(truth) - sum(truth)
    return {
        "false_negative_rate": sum(t and not f for t, f in zip(truth, flag)) / pos if pos else 0.0,
        "false_alarm_rate": sum(f and not t for t, f in zip(truth, flag)) / neg if neg else 0.0,
    }
