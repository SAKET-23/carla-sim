"""Tracking metrics: adapter to TrackEval (MIT) HOTA/CLEAR/Identity, velocity error, NIS/NEES, mode latency."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import chi2

# TrackEval 12c8791 still uses the numpy aliases removed in 1.24 (np.float, np.int, np.bool).
for _n, _t in (("float", float), ("int", int), ("bool", bool)):
    if _n not in vars(np):
        setattr(np, _n, _t)

from trackeval.metrics import CLEAR, HOTA, Identity

FrameBoxes = tuple[np.ndarray, np.ndarray, np.ndarray]  # ids (N,), classes (N,), xy (N, 2)


def to_trackeval(gt: Sequence[FrameBoxes], pred: Sequence[FrameBoxes], d_max: float = 4.0) -> dict:
    """TrackEval sequence data: similarity max(0, 1 - d/d_max), 0 across classes, ids remapped to 0..n-1."""
    gt_map: dict[int, int] = {}
    pr_map: dict[int, int] = {}
    out: dict = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for (gi, gc, gx), (pi, pc, px) in zip(gt, pred, strict=True):
        out["gt_ids"].append(np.array([gt_map.setdefault(int(i), len(gt_map)) for i in gi], dtype=int))
        out["tracker_ids"].append(np.array([pr_map.setdefault(int(i), len(pr_map)) for i in pi], dtype=int))
        d = np.linalg.norm(
            np.asarray(gx, float).reshape(-1, 1, 2) - np.asarray(px, float).reshape(1, -1, 2), axis=-1
        )
        sim = np.maximum(0.0, 1.0 - d / d_max)
        out["similarity_scores"].append(
            sim * (np.asarray(gc).reshape(-1, 1) == np.asarray(pc).reshape(1, -1))
        )
    out.update(
        num_timesteps=len(out["gt_ids"]),
        num_gt_ids=len(gt_map),
        num_tracker_ids=len(pr_map),
        num_gt_dets=sum(len(i) for i in out["gt_ids"]),
        num_tracker_dets=sum(len(i) for i in out["tracker_ids"]),
    )
    return out


def tracking_scores(gt: Sequence[FrameBoxes], pred: Sequence[FrameBoxes]) -> dict:
    data = to_trackeval(gt, pred)
    h, c, i = HOTA().eval_sequence(data), CLEAR({}).eval_sequence(data), Identity({}).eval_sequence(data)
    return {
        "HOTA": float(np.mean(h["HOTA"])),
        "DetA": float(np.mean(h["DetA"])),
        "AssA": float(np.mean(h["AssA"])),
        "MOTA": float(c["MOTA"]),
        "MOTP": float(c["MOTP"]),
        "IDF1": float(i["IDF1"]),
        "IDSW": int(c["IDSW"]),
    }


def velocity_errors(tracks, gt, dt=0.05, bins=((0, 20), (20, 40), (40, 70)), min_life_s=1.0) -> dict:
    """Speed-vector error per range bin. tracks, gt: per frame, sequences of ObjectState matched by id,
    ego at the origin. A track counts only after min_life_s of life."""
    errs: dict[tuple, list[float]] = {b: [] for b in bins}
    born: dict[int, int] = {}
    for k, (trk, g) in enumerate(zip(tracks, gt, strict=True)):
        truth = {o.id: o for o in g}
        for o in trk:
            born.setdefault(o.id, k)
            t = truth.get(o.id)
            if t is None or (k - born[o.id]) * dt < min_life_s:
                continue
            r = np.hypot(t.x, t.y)
            for b in bins:
                if b[0] <= r < b[1]:
                    errs[b].append(float(np.hypot(o.vx - t.vx, o.vy - t.vy)))
    return {
        b: {
            "n": len(e),
            "mean": float(np.mean(e)) if e else np.nan,
            "rmse": float(np.sqrt(np.mean(np.square(e)))) if e else np.nan,
        }
        for b, e in errs.items()
    }


def nis_nees(nis: np.ndarray, nees: np.ndarray, dof: int) -> dict:
    """Mean NIS/NEES with the 95 % chi-square bounds on the mean of n samples, and the share of
    samples inside the single-sample bounds."""
    n = len(nis)
    lo, hi = chi2.ppf(0.025, dof * n) / n, chi2.ppf(0.975, dof * n) / n
    lo1, hi1 = chi2.interval(0.95, dof)
    inside = lambda x: float(np.mean((x >= lo1) & (x <= hi1)))
    return {
        "mean_nis": float(np.mean(nis)),
        "mean_nees": float(np.mean(nees)),
        "lo": float(lo),
        "hi": float(hi),
        "share_inside_nis": inside(nis),
        "share_inside_nees": inside(nees),
    }


def nees_inside_neff(nees: np.ndarray, dof: int, correct: bool = True) -> bool:
    """Is the series mean inside the 95 % chi-square bounds? With `correct`, the sample count is the effective
    one, N_eff = N (1 - rho) / (1 + rho) from the lag-1 autocorrelation rho (clipped at 0), since NEES samples
    of one run are strongly autocorrelated."""
    n = len(nees)
    d = nees - np.mean(nees)
    rho = float(d[1:] @ d[:-1] / (d @ d)) if correct and n > 2 and d @ d > 0 else 0.0
    m = max(1.0, n * (1 - max(rho, 0.0)) / (1 + max(rho, 0.0)))
    lo, hi = chi2.ppf(0.025, dof * m) / m, chi2.ppf(0.975, dof * m) / m
    return bool(lo <= np.mean(nees) <= hi)


def model_switch_latency(mu: np.ndarray, t: np.ndarray, t_onset: float, model: int, thresh=0.5) -> float:
    """Seconds from t_onset until mu[:, model] first exceeds thresh; inf if never."""
    hit = np.flatnonzero((t >= t_onset) & (mu[:, model] > thresh))
    return float(t[hit[0]] - t_onset) if len(hit) else float("inf")
