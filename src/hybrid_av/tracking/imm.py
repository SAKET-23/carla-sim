"""IMM over CV, CA and CTRV motion models on the shared 7-state [x, y, z, v, psi, psi_dot, a].

A frozen component (CV: psi_dot, a; CA: psi_dot; CTRV: a) has a zero row in F and
gets variance `q_frozen` per step so P stays positive definite (topics/tracking.md 4.1).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import expm, logm

Q_FROZEN = 0.01**2
_TAYLOR_W = 1e-6
_X, _Y, _Z, _V, _PSI, _W, _A = range(7)


def _ctrv_xy(v, psi, w, dt):
    """Displacement (dx, dy), d/dv, d/dpsi, d/dw of it; Taylor branch for |w| < 1e-6."""
    if abs(w) < _TAYLOR_W:
        c, s = np.cos(psi), np.sin(psi)
        d = np.array([dt * c - s * w * dt**2 / 2, dt * s + c * w * dt**2 / 2])
        dpsi = np.array([-v * dt * s - v * c * w * dt**2 / 2, v * dt * c - v * s * w * dt**2 / 2])
        dw = np.array([-v * s * dt**2 / 2, v * c * dt**2 / 2])
        return v * d, d, dpsi, dw
    p2 = psi + w * dt
    # product form of v/w * (sin p2 - sin psi): no cancellation for small w
    pm, sc = psi + w * dt / 2, v * dt * np.sinc(w * dt / 2 / np.pi)
    dx, dy = sc * np.cos(pm), sc * np.sin(pm)
    d = np.array([(np.sin(p2) - np.sin(psi)) / w, (np.cos(psi) - np.cos(p2)) / w])
    dpsi = np.array([v / w * (np.cos(p2) - np.cos(psi)), v / w * (np.sin(p2) - np.sin(psi))])
    dw = np.array([dt * v / w * np.cos(p2) - dx / w, dt * v / w * np.sin(p2) - dy / w])
    return np.array([dx, dy]), d, dpsi, dw


def motion_jacobian(model: Literal["cv", "ca", "ctrv"], x: np.ndarray, dt: float) -> np.ndarray:
    """Analytic (7, 7) Jacobian of the model transition at x."""
    v, psi, w, a = x[_V], x[_PSI], x[_W], x[_A]
    J = np.zeros((7, 7))
    J[_X, _X] = J[_Y, _Y] = J[_Z, _Z] = J[_V, _V] = J[_PSI, _PSI] = 1.0
    if model == "ctrv":
        _, dv, dpsi, dw = _ctrv_xy(v, psi, w, dt)
        J[_X, _V], J[_Y, _V] = dv
        J[_X, _PSI], J[_Y, _PSI] = dpsi
        J[_X, _W], J[_Y, _W] = dw
        J[_PSI, _W], J[_W, _W] = dt, 1.0
        return J
    c, s = np.cos(psi), np.sin(psi)
    ds = v * dt + (a * dt**2 / 2 if model == "ca" else 0.0)
    J[_X, _V], J[_Y, _V] = dt * c, dt * s
    J[_X, _PSI], J[_Y, _PSI] = -ds * s, ds * c
    if model == "ca":
        J[_X, _A], J[_Y, _A] = dt**2 / 2 * c, dt**2 / 2 * s
        J[_V, _A], J[_A, _A] = dt, 1.0
    return J


def _step(model, x, dt):
    v, psi, w, a = x[_V], x[_PSI], x[_W], x[_A]
    out = x.copy()
    if model == "ctrv":
        out[[_X, _Y]] += _ctrv_xy(v, psi, w, dt)[0]
        out[_PSI], out[_A] = psi + w * dt, 0.0
        return out
    ds = v * dt + (a * dt**2 / 2 if model == "ca" else 0.0)
    out[_X] += ds * np.cos(psi)
    out[_Y] += ds * np.sin(psi)
    out[_V] = v + (a * dt if model == "ca" else 0.0)
    out[_W] = 0.0
    out[_A] = a if model == "ca" else 0.0
    return out


def _wrap(x):
    x[_PSI] = (x[_PSI] + np.pi) % (2 * np.pi) - np.pi
    return x


def _block(q, dt, i, j):
    """Continuous white-noise block on (i, j) = (state, its derivative), density q."""
    return {(i, i): q * dt**3 / 3, (i, j): q * dt**2 / 2, (j, i): q * dt**2 / 2, (j, j): q * dt}


def _predict(model, x, P, dt, noise, frozen, q_frozen):
    F = motion_jacobian(model, x, dt)
    for i in frozen:
        F[i] = 0.0
    Q = np.zeros((7, 7))
    for (i, j), var in noise.items():
        Q[i, j] = var
    for i in frozen:
        Q[i, i] = q_frozen
    P = F @ P @ F.T + Q
    return _wrap(_step(model, x, dt)), 0.5 * (P + P.T)


def cv7_predict(x, P, dt, q, q_frozen=Q_FROZEN):
    """CV; q = (q_v, q_psi) white-noise densities, (m/s)^2/s and rad^2/s. q_frozen: variance per step."""
    q_v, q_psi = q
    return _predict("cv", x, P, dt, {(_V, _V): q_v * dt, (_PSI, _PSI): q_psi * dt}, (_W, _A), q_frozen)


def ca_predict(x, P, dt, q, q_frozen=Q_FROZEN):
    """CA; q = q_jerk white-noise density, (m/s^2)^2/s, block on (v, a). q_frozen: variance per step."""
    return _predict("ca", x, P, dt, _block(q, dt, _V, _A), (_W,), q_frozen)


def ctrv_predict(x, P, dt, q, q_frozen=Q_FROZEN):
    """CTRV; q = q_psidd density, (rad/s^2)^2/s, block on (psi, psi_dot). q_frozen: variance per step."""
    return _predict("ctrv", x, P, dt, _block(q, dt, _PSI, _W), (_A,), q_frozen)


MU_FLOOR = 1e-4


@dataclass(frozen=True, slots=True)
class ImmConfig:
    """Defaults are the TRK-03 grid optimum on synthetic seeds 0-99 (results/x3/tracking/TRK-03.md)."""

    q_v: float = 0.3  # (m/s)^2/s, white-noise density
    q_psi: float = 0.9  # rad^2/s
    q_jerk: float = 1.0  # (m/s^2)^2/s
    q_psidd: float = 0.09  # (rad/s^2)^2/s
    q_frozen: float = 1e-4  # variance per step
    pi_diag: float = 0.95
    pi_off: float = 0.025
    dt_ref: float = 0.05
    v_min: float = 0.5


@dataclass(frozen=True, slots=True)
class ImmState:
    x: np.ndarray  # (3, 7), model order [CV, CA, CTRV]
    P: np.ndarray  # (3, 7, 7)
    mu: np.ndarray  # (3,)


def pi_at(cfg: ImmConfig, dt: float) -> np.ndarray:
    """Transition matrix for step dt: expm(logm(Pi_ref) * dt / dt_ref)."""
    pi = np.full((3, 3), cfg.pi_off) + np.eye(3) * (cfg.pi_diag - cfg.pi_off)
    return expm(logm(pi).real * dt / cfg.dt_ref).real


def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _moment_match(x, P, w):
    """Weighted mean (heading by circular mean) and covariance with wrapped heading spread."""
    m = w @ x
    m[_PSI] = np.arctan2(w @ np.sin(x[:, _PSI]), w @ np.cos(x[:, _PSI]))
    d = x - m
    d[:, _PSI] = _wrap_angle(d[:, _PSI])
    return m, np.einsum("i,ijk->jk", w, P) + np.einsum("i,ij,ik->jk", w, d, d)


def imm_mix(s: ImmState, pi: np.ndarray) -> ImmState:
    c = pi.T @ s.mu
    w = pi * s.mu[:, None] / c  # w[i, j]: weight of model i in mixed model j
    out = [_moment_match(s.x, s.P, w[:, j]) for j in range(3)]
    return ImmState(np.array([o[0] for o in out]), np.array([o[1] for o in out]), c)


def imm_predict(s: ImmState, dt: float, cfg: ImmConfig) -> ImmState:
    m = imm_mix(s, pi_at(cfg, dt))
    models = [(cv7_predict, (cfg.q_v, cfg.q_psi)), (ca_predict, cfg.q_jerk), (ctrv_predict, cfg.q_psidd)]
    out = [f(m.x[j], m.P[j], dt, q, q_frozen=cfg.q_frozen) for j, (f, q) in enumerate(models)]
    return ImmState(np.array([o[0] for o in out]), np.array([o[1] for o in out]), m.mu)


def imm_update(
    s: ImmState,
    z: np.ndarray,
    h: Callable[[np.ndarray], np.ndarray],
    H: Callable[[np.ndarray], np.ndarray],
    R: np.ndarray,
    wrap: Sequence[int] = (),
) -> ImmState:
    xs, Ps, logl = [], [], np.zeros(3)
    for j in range(3):
        x, P = s.x[j], s.P[j]
        Hj = H(x)
        y = z - h(x)
        for r in wrap:
            y[r] = _wrap_angle(y[r])
        S = Hj @ P @ Hj.T + R
        K = np.linalg.solve(S, Hj @ P).T
        I_KH = np.eye(7) - K @ Hj
        xs.append(_wrap(x + K @ y))
        Ps.append(I_KH @ P @ I_KH.T + K @ R @ K.T)
        logl[j] = -0.5 * (y @ np.linalg.solve(S, y) + np.linalg.slogdet(2 * np.pi * S)[1])
    mu = s.mu * np.exp(logl - logl.max())
    mu = MU_FLOOR + (1 - 3 * MU_FLOOR) * mu / mu.sum()  # floor keeps every model revivable
    return ImmState(np.array(xs), np.array(Ps), mu)


def imm_combine(s: ImmState, v_min: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    x, P = _moment_match(s.x, s.P, s.mu)
    if x[_V] < v_min:  # heading is unobservable at creep speed
        x[_W] = 0.0
    return x, P
