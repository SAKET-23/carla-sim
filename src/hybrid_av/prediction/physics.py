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


def _radius(P: np.ndarray, r_max: float) -> float:
    return min(r_max, float(np.sqrt(CHI2_2_90 * np.linalg.eigvalsh(P[:2, :2])[-1])))


def _across(P: np.ndarray, psi: float, r_max: float) -> float:
    """90 % semi-axis of the position covariance across heading psi."""
    n = np.array([-np.sin(psi), np.cos(psi)])
    return min(r_max, float(np.sqrt(CHI2_2_90 * n @ P[:2, :2] @ n)))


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
    v, psi, a0, w0 = x[3], x[4], x[6], x[5]
    px[0], py[0], ppsi[0], rad[0] = x[0], x[1], psi, _radius(P, cfg.r_max)
    rac[0] = _across(P, psi, cfg.r_max)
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
        ppsi[k + 1], rad[k + 1], rac[k + 1] = psi, _radius(P, cfg.r_max), _across(P, psi, cfg.r_max)
    return Hypothesis(1.0, px, py, ppsi, rad, np.minimum(rac, rad))
