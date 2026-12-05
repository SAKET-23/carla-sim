"""Damped physics rollout (topics/prediction.md 4.1): decaying acceleration and yaw rate, covariance radius."""

import dataclasses
from dataclasses import dataclass

import numpy as np

from hybrid_av.tracking.imm import _A, _PSI, _TAYLOR_W, _V, _W, _X, _Y, _Z, ImmConfig, _block, _noise
from hybrid_av.types import Hypothesis, TrackDetail

CHI2_2_90 = 4.605
_MODELS = ("cv", "ca", "ctrv")


@dataclass(frozen=True, slots=True)
class PhysicsConfig:
    tau_a: float = 3.0
    tau_psi: float = 3.0
    v_max: float = 40.0
    r_max: float = 4.0
    v_stationary: float = 0.3
    p_min: float = (
        0.15  # IMM models below this probability get no hypothesis (the planner ignores them: spec_prob_min)
    )
    q_scale: float = 0.3  # prediction-time process noise over the tracker's, PRD-04 fits


def _axes(P: np.ndarray, psi: float, r_max: float) -> tuple[float, float]:
    """(along, across) 90 % semi-axes in the heading frame (u, v). Sigma <= diag(uSu + |uSv|, vSv + |uSv|), so the axis-aligned
    ellipse of these semi-axes contains the true covariance ellipse, whatever the heading; the along axis is also at least
    the largest-eigenvalue radius the circle used."""
    u, v = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
    S = P[:2, :2]
    off = abs(u @ S @ v)
    a2 = max(
        u @ S @ u + off, np.linalg.eigvalsh(S)[-1]
    )  # never below the old isotropic radius: its coverage is kept
    return min(r_max, float(np.sqrt(CHI2_2_90 * a2))), min(
        r_max, float(np.sqrt(CHI2_2_90 * (v @ S @ v + off)))
    )


def _jacobians(m: np.ndarray, v, psi, w, a, dt: float) -> np.ndarray:
    """(N, 7, 7) motion Jacobians of models m (0 cv, 1 ca, 2 ctrv): motion_jacobian over N states at once."""
    n = len(m)
    J = np.zeros((n, 7, 7))
    for i in (_X, _Y, _Z, _V, _PSI):
        J[:, i, i] = 1.0
    c, s = np.cos(psi), np.sin(psi)
    ca, ctrv = m == 1, m == 2
    ds = v * dt + np.where(ca, a * dt**2 / 2, 0.0)
    ws = np.where(np.abs(w) < _TAYLOR_W, 1.0, w)  # the Taylor branch below replaces these
    p2, pm = psi + w * dt, psi + w * dt / 2
    sc = v * dt * np.sinc(w * dt / 2 / np.pi)
    dx, dy = sc * np.cos(pm), sc * np.sin(pm)
    small = np.abs(w) < _TAYLOR_W
    dv = np.where(small[:, None], np.stack([dt * c - s * w * dt**2 / 2, dt * s + c * w * dt**2 / 2], 1), 0)
    dv = np.where(
        small[:, None], dv, np.stack([(np.sin(p2) - np.sin(psi)) / ws, (np.cos(psi) - np.cos(p2)) / ws], 1)
    )
    dpsi = np.where(
        small[:, None],
        np.stack([-v * dt * s - v * c * w * dt**2 / 2, v * dt * c - v * s * w * dt**2 / 2], 1),
        np.stack([v / ws * (np.cos(p2) - np.cos(psi)), v / ws * (np.sin(p2) - np.sin(psi))], 1),
    )
    dw = np.where(
        small[:, None],
        np.stack([-v * s * dt**2 / 2, v * c * dt**2 / 2], 1),
        np.stack([dt * v / ws * np.cos(p2) - dx / ws, dt * v / ws * np.sin(p2) - dy / ws], 1),
    )
    J[:, _X, _V], J[:, _Y, _V] = np.where(ctrv[:, None], dv, np.stack([dt * c, dt * s], 1)).T
    J[:, _X, _PSI], J[:, _Y, _PSI] = np.where(ctrv[:, None], dpsi, np.stack([-ds * s, ds * c], 1)).T
    J[:, _X, _W], J[:, _Y, _W] = np.where(ctrv[:, None], dw, 0.0).T
    J[:, _PSI, _W] = np.where(ctrv, dt, 0.0)
    J[:, _W, _W] = ctrv
    J[:, _X, _A], J[:, _Y, _A] = np.where(ca[:, None], np.stack([dt**2 / 2 * c, dt**2 / 2 * s], 1), 0.0).T
    J[:, _V, _A] = np.where(ca, dt, 0.0)
    J[:, _A, _A] = ca
    return J


def _axes_batch(P: np.ndarray, psi: np.ndarray, r_max: float) -> tuple[np.ndarray, np.ndarray]:
    """_axes over N objects: the largest eigenvalue of the symmetric 2x2 block in closed form."""
    S = 0.5 * (P[:, :2, :2] + P[:, :2, :2].transpose(0, 2, 1))
    u = np.stack([np.cos(psi), np.sin(psi)], 1)
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    Su, Sv = np.einsum("nij,nj->ni", S, u), np.einsum("nij,nj->ni", S, v)
    off = np.abs((u * Sv).sum(1))
    lam = 0.5 * (S[:, 0, 0] + S[:, 1, 1]) + np.hypot(0.5 * (S[:, 0, 0] - S[:, 1, 1]), S[:, 0, 1])
    a2 = np.maximum((u * Su).sum(1) + off, lam)
    return (
        np.minimum(r_max, np.sqrt(CHI2_2_90 * a2)),
        np.minimum(r_max, np.sqrt(CHI2_2_90 * ((v * Sv).sum(1) + off))),
    )


def rollout_physics_batch(
    details: list[TrackDetail], cfg: PhysicsConfig, steps: int = 30, dt: float = 0.1
) -> list[Hypothesis]:
    """rollout_physics for N objects at once: the 30 steps run in numpy over the object axis (PRD-09)."""
    x = np.stack([d.x for d in details]).astype(float)
    P = np.stack([d.P for d in details]).astype(float)
    mu = np.stack([d.mu for d in details])
    # a is weighted by the CA probability and its signal-to-noise (F9): noise extrapolated over 3 s is worse than a straight
    # line. The same shrinkage on yaw rate was tried and rejected: turn FDE@1 1.252 -> 1.810 m
    a0 = x[:, 6] * mu[:, 1] * x[:, 6] ** 2 / (x[:, 6] ** 2 + P[:, _A, _A] + 1e-12)
    return _rollout(x, P, np.argmax(mu, 1), a0, x[:, 5], cfg, steps, dt)


def rollout_physics_models_batch(
    details: list[TrackDetail],
    cfg: PhysicsConfig,
    steps: int = 30,
    dt: float = 0.1,
    top_only: list[bool] | None = None,
) -> list[list[Hypothesis]]:
    """D6: one hypothesis per IMM model with mu >= cfg.p_min (the most probable always), rolled out from that model's own
    state and covariance (CV has no yaw rate and no acceleration, CA no yaw rate, CTRV no acceleration); prob = mu
    renormalised, sorted by it. top_only keeps the most probable model alone (the lane blend uses only that one). A detail
    without per-model states, or a stationary one, keeps the single combined hypothesis."""
    out = [None] * len(details)
    sel = {}  # detail -> model indices to roll out, most probable first
    for i, d in enumerate(details):
        if d.xm is not None and d.x[3] >= cfg.v_stationary:
            order = np.argsort(-d.mu, kind="stable")
            sel[i] = (
                order[:1]
                if top_only and top_only[i]
                else order[(d.mu[order] >= cfg.p_min) | (np.arange(3) == 0)]
            )
    if sel:
        x = np.concatenate([details[i].xm[k] for i, k in sel.items()]).astype(float)
        P = np.concatenate([details[i].Pm[k] for i, k in sel.items()]).astype(float)
        x[:, 4] = np.repeat(
            [details[i].x[4] for i in sel], [len(k) for k in sel.values()]
        )  # the tracker's smoothed heading
        m = np.concatenate(list(sel.values()))
        snr = x[:, 6] ** 2 / (x[:, 6] ** 2 + P[:, _A, _A] + 1e-12)
        hs = _rollout(
            x, P, m, np.where(m == 1, x[:, 6] * snr, 0.0), np.where(m == 2, x[:, 5], 0.0), cfg, steps, dt
        )
        at = 0
        for i, k in sel.items():
            p = details[i].mu[k] / details[i].mu[k].sum()
            out[i] = [dataclasses.replace(h, prob=float(q)) for h, q in zip(hs[at : at + len(k)], p)]
            at += len(k)
    rest = [i for i in range(len(details)) if out[i] is None]
    for i, h in zip(rest, rollout_physics_batch([details[i] for i in rest], cfg, steps, dt) if rest else []):
        out[i] = [h]
    return out


def rollout_physics_models(
    detail: TrackDetail, cfg: PhysicsConfig, steps: int = 30, dt: float = 0.1
) -> list[Hypothesis]:
    return rollout_physics_models_batch([detail], cfg, steps, dt)[0]


def _rollout(x, P, m, a0, w0, cfg: PhysicsConfig, steps: int, dt: float) -> list[Hypothesis]:
    """Damped rollout of N states x (N, 7) with covariances P, model index m (0 cv, 1 ca, 2 ctrv), initial a0 and w0."""
    n = len(x)
    noise = ImmConfig()
    Q = np.stack(
        [
            cfg.q_scale * _noise(qn, fr, noise.q_frozen)
            for qn, fr in (
                ({(_V, _V): noise.q_v * dt, (_PSI, _PSI): noise.q_psi * dt}, (_W, _A)),
                (_block(noise.q_jerk, dt, _V, _A), (_W,)),
                (_block(noise.q_psidd, dt, _PSI, _W), (_A,)),
            )
        ]
    )[m]
    stationary = x[:, 3] < cfg.v_stationary
    v, psi = x[:, 3].copy(), x[:, 4].copy()
    # the state path does not depend on P, so the Jacobians of all steps are built in one call and only the P recursion loops
    px, py, ppsi, vs, ws, as_ = np.empty((6, steps + 1, n))
    px[0], py[0], ppsi[0] = x[:, 0], x[:, 1], psi
    move = ~stationary
    for k in range(steps):
        a, w = a0 * np.exp(-k * dt / cfg.tau_a), w0 * np.exp(-k * dt / cfg.tau_psi)
        vs[k], ws[k], as_[k] = v, w, a
        v_new = np.clip(v + a * dt, 0.0, cfg.v_max)
        ds = 0.5 * (v + v_new) * dt
        px[k + 1] = px[k] + move * ds * np.cos(psi + 0.5 * w * dt)
        py[k + 1] = py[k] + move * ds * np.sin(psi + 0.5 * w * dt)
        v, psi = v_new, psi + w * dt
        ppsi[k + 1] = psi
    F = _jacobians(
        np.tile(m, steps),
        vs[:steps].ravel(),
        ppsi[:steps].ravel(),
        ws[:steps].ravel(),
        as_[:steps].ravel(),
        dt,
    )
    F = F.reshape(steps, n, 7, 7)
    Ps = np.empty((steps + 1, n, 7, 7))
    Ps[0] = P
    for k in range(steps):
        Ps[k + 1] = F[k] @ Ps[k] @ F[k].transpose(0, 2, 1) + Q
    rad, rac = _axes_batch(Ps.reshape(-1, 7, 7), ppsi.ravel(), cfg.r_max)
    rad, rac = rad.reshape(steps + 1, n), rac.reshape(steps + 1, n)
    return [Hypothesis(1.0, px[:, i], py[:, i], ppsi[:, i], rad[:, i], rac[:, i]) for i in range(n)]


def rollout_physics(detail: TrackDetail, cfg: PhysicsConfig, steps: int = 30, dt: float = 0.1) -> Hypothesis:
    return rollout_physics_batch([detail], cfg, steps, dt)[0]
