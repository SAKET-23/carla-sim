"""Diagnosis of the KISS-ICP anchor error: separates a rotation about the anchor from a constant offset."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from hybrid_av.eval.ate import first_distance_mask


@dataclass(frozen=True)
class AnchorFit:
    dyaw_rad: (
        float  # rotation about the anchor (first masked sample) that turns the ground truth into the estimate
    )
    d_along: float  # constant offset of the estimate at the anchor, along / across the ground-truth heading there, m
    d_cross: float
    resid_total: float  # unaligned RMS over the mask
    resid_after_yaw: float  # RMS after removing only the rotation / only the offset
    resid_after_pos: float


def _rot(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _rms(d: np.ndarray) -> float:
    return float(np.sqrt((d**2).sum(1).mean()))


def fit_anchor(est: np.ndarray, gt: np.ndarray, first_m: float | None = 100.0) -> AnchorFit:
    m = first_distance_mask(gt, first_m)
    e, g = est[m], gt[m]
    a = g[0]
    q, p = g - a, e - a  # closed-form 2-D rotation LS, wrap-safe (vectors, no angle differences)
    dyaw = float(np.arctan2((q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0]).sum(), (q * p).sum()))
    d = (e - g).mean(0)
    k = min(5, len(g) - 1)
    h = (g[k] - g[0]) / np.linalg.norm(g[k] - g[0])
    return AnchorFit(
        dyaw, float(d @ h), float(d @ np.array([-h[1], h[0]])), _rms(e - g),
        _rms(e - (q @ _rot(dyaw).T + a)), _rms(e - d - g),
    )  # fmt: skip


def classify(fit: AnchorFit) -> Literal["yaw", "pos", "none"]:
    if fit.resid_total < 1e-6:
        return "none"
    gain = {
        "yaw": 1 - fit.resid_after_yaw / fit.resid_total,
        "pos": 1 - fit.resid_after_pos / fit.resid_total,
    }
    best = max(gain, key=gain.get)
    return best if gain[best] >= 0.6 else "none"


def inject(gt, *, dyaw=0.0, d_along=0.0, d_cross=0.0, lag_ticks=0, anchor=0) -> np.ndarray:
    """Map-frame estimate anchored at gt[anchor]: stamp lag, then rotation about the anchor, then offset."""
    n = len(gt)
    i = np.arange(n) - lag_ticks
    est = gt[np.clip(i, 0, n - 1)] + (i - np.clip(i, 0, n - 1))[:, None] * (
        gt[1] - gt[0]
    )  # extrapolate before t0
    est = est - est[anchor] + gt[anchor]  # the anchor absorbs a constant lag
    h = gt[anchor + 1] - gt[anchor]
    h = h / np.linalg.norm(h)
    off = d_along * h + d_cross * np.array([-h[1], h[0]])
    return (est - gt[anchor]) @ _rot(dyaw).T + gt[anchor] + off


def replay_core(gt_msgs, odom_msgs, **core_kw) -> np.ndarray:
    """Feed LocalizationCore in receive-time order (ground truth first on ties); messages are
    (recv_s, stamp_s, x, y, yaw). Returns (t, x, y) of every output."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ros2_ws/src/hybrid_av_nodes"))
    from hybrid_av_nodes.localization_core import LocalizationCore

    from hybrid_av.types import EgoState

    core = LocalizationCore(**core_kw)
    out = []
    for _, kind, (t, x, y, yaw) in sorted(
        [(m[0], 0, m[1:]) for m in gt_msgs] + [(m[0], 1, m[1:]) for m in odom_msgs], key=lambda r: r[:2]
    ):
        if kind == 0:
            core.on_ground_truth(t, EgoState(t=t, x=x, y=y, psi=yaw, vx=0.0, vy=0.0, r=0.0))
        elif (ego := core.on_odom(t, x, y, yaw)) is not None:
            out.append((t, ego.x, ego.y))
    return np.array(out)
