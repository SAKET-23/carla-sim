"""Damped physics rollout (topics/prediction.md 4.1): decaying acceleration and yaw rate, covariance radius."""

from dataclasses import dataclass

import numpy as np

from hybrid_av.tracking.imm import _A, _PSI, _V, _W, ImmConfig, _block, _noise, motion_jacobian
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


def rollout_physics(detail: TrackDetail, cfg: PhysicsConfig, steps: int = 30, dt: float = 0.1) -> Hypothesis:
    x, P = detail.x.astype(float), detail.P.astype(float)
    model = _MODELS[int(np.argmax(detail.mu))]
    noise = ImmConfig()
    stationary = x[3] < cfg.v_stationary
    q_noise, frozen = {
        "cv": ({(_V, _V): noise.q_v * dt, (_PSI, _PSI): noise.q_psi * dt}, (_W, _A)),
        "ca": (_block(noise.q_jerk, dt, _V, _A), (_W,)),
        "ctrv": (_block(noise.q_psidd, dt, _PSI, _W), (_A,)),
    }[model]
    q = cfg.q_scale * _noise(q_noise, frozen, noise.q_frozen)
    px, py, ppsi, rad, rac = np.empty((5, steps + 1))
    v, psi = x[3], x[4]
    # a and w are weighted by their model's probability and signal-to-noise (F9): the tracker's raw estimate is noise
    # when the model that carries it is improbable, and noise extrapolated over 3 s is worse than a straight line
    a0 = x[6] * detail.mu[1] * x[6] ** 2 / (x[6] ** 2 + P[_A, _A] + 1e-12)
    w0 = x[5] * detail.mu[2] * x[5] ** 2 / (x[5] ** 2 + P[_W, _W] + 1e-12)
    px[0], py[0], ppsi[0] = x[0], x[1], psi
    rad[0], rac[0] = _axes(P, psi, cfg.r_max)
    for k in range(steps):
        t = k * dt
        a, w = a0 * np.exp(-t / cfg.tau_a), w0 * np.exp(-t / cfg.tau_psi)
        F = motion_jacobian(model, np.array([px[k], py[k], 0.0, v, psi, w, a]), dt)
        P = F @ P @ F.T + q
        v_new = float(np.clip(v + a * dt, 0.0, cfg.v_max))
        psi_new = psi + w * dt
        if stationary:
            px[k + 1], py[k + 1] = px[k], py[k]
        else:
            ds = 0.5 * (v + v_new) * dt
            px[k + 1] = px[k] + ds * np.cos(psi + 0.5 * w * dt)
            py[k + 1] = py[k] + ds * np.sin(psi + 0.5 * w * dt)
        v, psi = v_new, psi_new
        ppsi[k + 1] = psi
        rad[k + 1], rac[k + 1] = _axes(P, psi, cfg.r_max)
    return Hypothesis(1.0, px, py, ppsi, rad, rac)
