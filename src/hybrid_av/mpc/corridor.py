"""Reference, corridor and resampled predictions from the planner's LocalTrajectory (control-1 task 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hybrid_av.mpc.controller import Reference
from hybrid_av.types import Corridor, LocalTrajectory, PredictedObject

STALE_S = 0.5  # s, age at node 0 beyond which the trajectory is flagged
PRED_DT = 0.1  # s, sample spacing of Hypothesis arrays (02-architecture section 3)


@dataclass(frozen=True, slots=True)
class ResampledObject:
    """A PredictedObject on the MPC node times. Arrays are (H, len(t_nodes)); prob is (H,)."""

    track_id: int
    size: tuple[float, float, float]
    prob: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    radius: np.ndarray
    radius_across: np.ndarray | None = None  # (H, len(t_nodes)); None: circle of `radius`


def _sample(traj: LocalTrajectory, t_nodes: np.ndarray) -> dict[str, np.ndarray | bool]:
    """Trajectory read at t_nodes - t0; the tail past its end continues at the last speed along the last heading."""
    tq = np.asarray(t_nodes, float) - traj.t0
    tc = np.minimum(tq, traj.t[-1])
    ip = lambda f: np.interp(tc, traj.t, f)
    psi = ip(np.unwrap(traj.psi))
    tail = np.maximum(tq - traj.t[-1], 0.0) * traj.v[-1]
    s_traj = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff(traj.x), np.diff(traj.y)))]
    )  # 0 at the first point
    return {
        "x": ip(traj.x) + tail * np.cos(psi),
        "y": ip(traj.y) + tail * np.sin(psi),
        "psi": psi,
        "v": ip(traj.v),
        "kappa": np.where(tail > 0.0, 0.0, ip(traj.kappa)),
        "s": np.interp(tc, traj.t, s_traj) + tail,
        "d_left": ip(traj.d_left),
        "d_right": ip(traj.d_right),
        "short": bool(np.any(tq > traj.t[-1] + 1e-9)),
        "stale": bool(tq[0] > STALE_S),
    }


def reference_from_trajectory(traj: LocalTrajectory, t_nodes: np.ndarray) -> tuple[Reference, bool]:
    """(ref, flag). Reference.s is arc length from the trajectory's first point (so ConstraintSpec.s_a, which
    is measured from the ego CG along the trajectory, is in the same measure). flag is True when the tail was
    extended (short) or the trajectory is older than STALE_S at node 0 (stale); the fallback chain acts on it.
    traj.status and traj.specs are not read: an empty specs tuple (stop_trajectory) is not 'no obstacles'."""
    d = _sample(traj, t_nodes)
    ref = Reference(d["x"], d["y"], d["psi"], d["v"], d["kappa"], d["s"])
    return ref, bool(d["short"] or d["stale"])


def corridor_from_trajectory(traj: LocalTrajectory, t_nodes: np.ndarray) -> Corridor:
    """Both sides as n.p <= c; d_left / d_right are signed offsets along the left normal. Row 0 is neutral."""
    d = _sample(traj, t_nodes)
    n = np.column_stack([-np.sin(d["psi"]), np.cos(d["psi"])])
    base = np.sum(n * np.column_stack([d["x"], d["y"]]), axis=1)
    n_left, c_left = n.copy(), base + d["d_left"]
    n_right, c_right = -n, -base - d["d_right"]
    for a, c in ((n_left, c_left), (n_right, c_right)):
        a[0], c[0] = 0.0, 1.0
    return Corridor(n_left, c_left, n_right, c_right)


def resample_predictions(
    preds: Sequence[PredictedObject], stamp: float, t_nodes: np.ndarray
) -> tuple[ResampledObject, ...]:
    """Hypotheses (samples every PRED_DT from stamp) read at t_nodes; the last pose is held beyond the samples."""
    tq = np.asarray(t_nodes, float) - stamp
    out = []
    for p in preds:
        rows = []
        for h in p.hypotheses:
            tt = PRED_DT * np.arange(len(h.x))
            rows.append([np.interp(tq, tt, f) for f in (h.x, h.y, np.unwrap(h.psi), h.radius)])
        x, y, psi, r = (np.array([r[i] for r in rows]).reshape(len(rows), len(tq)) for i in range(4))
        prob = np.array([h.prob for h in p.hypotheses])
        ell = all(h.radius_across is not None for h in p.hypotheses)
        ra = (
            np.array([np.interp(tq, PRED_DT * np.arange(len(h.x)), h.radius_across) for h in p.hypotheses])
            if ell
            else None
        )
        out.append(ResampledObject(p.track_id, p.size, prob, x, y, psi, r, ra))
    return tuple(out)
