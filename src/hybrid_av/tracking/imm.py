"""IMM over CV, CA and CTRV motion models on the shared 7-state [x, y, z, v, psi, psi_dot, a].

A frozen component (CV: psi_dot, a; CA: psi_dot; CTRV: a) has a zero row in F and
gets variance `q_frozen` per step so P stays positive definite (topics/tracking.md 4.1).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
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
    q_nest: float = 0.0  # share of the CV noise (q_v, q_psi) that CA and CTRV also carry, so the nested models never score a straight better
    pi_diag: float = 0.95
    pi_off: float = 0.025
    dt_ref: float = 0.05
    v_min: float = 0.5


@dataclass(frozen=True, slots=True)
class ImmState:
    x: np.ndarray  # (3, 7), model order [CV, CA, CTRV]
    P: np.ndarray  # (3, 7, 7)
    mu: np.ndarray  # (3,)


@lru_cache(maxsize=8)
def pi_at(cfg: ImmConfig, dt: float) -> np.ndarray:
    """Transition matrix for step dt: expm(logm(Pi_ref) * dt / dt_ref). Cached: one per tick, not per track."""
    return expm(_log_pi(cfg) * dt / cfg.dt_ref).real


@lru_cache(maxsize=2)
def _log_pi(cfg: ImmConfig) -> np.ndarray:
    pi = np.full((3, 3), cfg.pi_off) + np.eye(3) * (cfg.pi_diag - cfg.pi_off)
    return logm(pi).real


def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _moment_match(x, P, w):
    """Weighted mean (heading by circular mean) and covariance with wrapped heading spread."""
    m = w @ x
    m[_PSI] = np.arctan2(w @ np.sin(x[:, _PSI]), w @ np.cos(x[:, _PSI]))
    d = x - m
    d[:, _PSI] = _wrap_angle(d[:, _PSI])
    return m, np.einsum("i,ijk->jk", w, P) + np.einsum("i,ij,ik->jk", w, d, d)


def imm_mix_batch(x, P, mu, pi):
    """Mix N tracks at once: x (N, 3, 7), P (N, 3, 7, 7), mu (N, 3) -> mixed x, P and predicted mu."""
    c = np.einsum("ij,ni->nj", pi, mu)
    w = pi[None] * mu[:, :, None] / c[:, None, :]  # w[n, i, j]: weight of model i in mixed model j
    m = np.einsum("nij,nik->njk", w, x)
    m[..., _PSI] = np.arctan2(
        np.einsum("nij,ni->nj", w, np.sin(x[..., _PSI])), np.einsum("nij,ni->nj", w, np.cos(x[..., _PSI]))
    )
    d = x[:, :, None, :] - m[:, None]  # (n, i, j, 7)
    d[..., _PSI] = _wrap_angle(d[..., _PSI])
    Pm = np.einsum("nij,nikl->njkl", w, P) + np.einsum("nij,nijk,nijl->njkl", w, d, d)
    return m, Pm, c


def imm_mix(s: ImmState, pi: np.ndarray) -> ImmState:
    m, P, c = imm_mix_batch(s.x[None], s.P[None], s.mu[None], pi)
    return ImmState(m[0], P[0], c[0])


def _ctrv_xy_batch(v, psi, w, dt):
    """_ctrv_xy for arrays: (dx, dy), d/dv, d/dpsi, d/dw each stacked as (N, 2)."""
    small = np.abs(w) < _TAYLOR_W
    ws = np.where(small, 1.0, w)
    c, s = np.cos(psi), np.sin(psi)
    p2 = psi + ws * dt
    pm, sc = psi + ws * dt / 2, v * dt * np.sinc(ws * dt / 2 / np.pi)
    dx, dy = sc * np.cos(pm), sc * np.sin(pm)
    c2, s2 = np.cos(p2), np.sin(p2)
    d = [(s2 - s) / ws, (c - c2) / ws]
    dpsi = [v / ws * (c2 - c), v / ws * (s2 - s)]
    dw = [dt * v / ws * c2 - dx / ws, dt * v / ws * s2 - dy / ws]
    td = [dt * c - s * w * dt**2 / 2, dt * s + c * w * dt**2 / 2]
    tdpsi = [-v * dt * s - v * c * w * dt**2 / 2, v * dt * c - v * s * w * dt**2 / 2]
    tdw = [-v * s * dt**2 / 2, v * c * dt**2 / 2]
    pick = lambda a, b: np.stack([np.where(small, x, y) for x, y in zip(a, b)], -1)
    return pick([v * t for t in td], [dx, dy]), pick(td, d), pick(tdpsi, dpsi), pick(tdw, dw)


def _predict_batch(model, x, P, dt, Q, frozen):
    """_predict for N states: x (N, 7), P (N, 7, 7), Q (7, 7) already holding noise and frozen variance."""
    v, psi, w, a = x[:, _V], x[:, _PSI], x[:, _W], x[:, _A]
    n = len(x)
    F = np.zeros((n, 7, 7))
    for i in (_X, _Y, _Z, _V, _PSI):
        F[:, i, i] = 1.0
    out = x.copy()
    if model == "ctrv":
        disp, dv, dpsi, dw = _ctrv_xy_batch(v, psi, w, dt)
        F[:, _X, _V], F[:, _Y, _V] = dv[:, 0], dv[:, 1]
        F[:, _X, _PSI], F[:, _Y, _PSI] = dpsi[:, 0], dpsi[:, 1]
        F[:, _X, _W], F[:, _Y, _W] = dw[:, 0], dw[:, 1]
        F[:, _PSI, _W], F[:, _W, _W] = dt, 1.0
        out[:, [_X, _Y]] += disp
        out[:, _PSI], out[:, _A] = psi + w * dt, 0.0
    else:
        c, s = np.cos(psi), np.sin(psi)
        ca = model == "ca"
        ds = v * dt + (a * dt**2 / 2 if ca else 0.0)
        F[:, _X, _V], F[:, _Y, _V] = dt * c, dt * s
        F[:, _X, _PSI], F[:, _Y, _PSI] = -ds * s, ds * c
        out[:, _X] += ds * c
        out[:, _Y] += ds * s
        out[:, _V] = v + (a * dt if ca else 0.0)
        out[:, _W] = 0.0
        out[:, _A] = a if ca else 0.0
        if ca:
            F[:, _X, _A], F[:, _Y, _A] = dt**2 / 2 * c, dt**2 / 2 * s
            F[:, _V, _A], F[:, _A, _A] = dt, 1.0
    for i in frozen:
        F[:, i] = 0.0
    P = F @ P @ F.transpose(0, 2, 1) + Q
    out[:, _PSI] = _wrap_angle(out[:, _PSI])
    return out, 0.5 * (P + P.transpose(0, 2, 1))


def _noise(noise, frozen, q_frozen):
    Q = np.zeros((7, 7))
    for (i, j), var in noise.items():
        Q[i, j] = var
    for i in frozen:
        Q[i, i] = q_frozen
    return Q


def imm_predict_batch(x, P, mu, dt: float, cfg: ImmConfig):
    """Predict N IMM tracks at once (x (N, 3, 7), P (N, 3, 7, 7), mu (N, 3)); same maths as imm_predict."""
    m, Pm, c = imm_mix_batch(x, P, mu, pi_at(cfg, dt))
    cv_noise = {(_V, _V): cfg.q_v * dt, (_PSI, _PSI): cfg.q_psi * dt}
    nest = {k: cfg.q_nest * v for k, v in cv_noise.items()}
    add = lambda q: {k: q.get(k, 0.0) + nest.get(k, 0.0) for k in q.keys() | nest.keys()}
    specs = [
        ("cv", cv_noise, (_W, _A)),
        ("ca", add(_block(cfg.q_jerk, dt, _V, _A)), (_W,)),
        ("ctrv", add(_block(cfg.q_psidd, dt, _PSI, _W)), (_A,)),
    ]
    xs, Ps = zip(
        *(
            _predict_batch(mod, m[:, j], Pm[:, j], dt, _noise(nz, fr, cfg.q_frozen), fr)
            for j, (mod, nz, fr) in enumerate(specs)
        )
    )
    return np.stack(xs, 1), np.stack(Ps, 1), c


def imm_predict(s: ImmState, dt: float, cfg: ImmConfig) -> ImmState:
    x, P, mu = imm_predict_batch(s.x[None], s.P[None], s.mu[None], dt, cfg)
    return ImmState(x[0], P[0], mu[0])


def imm_update(
    s: ImmState,
    z: np.ndarray,
    h: Callable[[np.ndarray], np.ndarray],
    H: Callable[[np.ndarray], np.ndarray],
    R: np.ndarray,
    wrap: Sequence[int] = (),
) -> ImmState:
    H3 = np.stack([H(x) for x in s.x])  # (3, m, 7)
    y = z - np.stack([h(x) for x in s.x])
    for r in wrap:
        y[:, r] = _wrap_angle(y[:, r])
    P = s.P
    S = H3 @ P @ H3.transpose(0, 2, 1) + R
    K = np.linalg.solve(S, H3 @ P).transpose(0, 2, 1)
    I_KH = np.eye(7) - K @ H3
    xs = s.x + np.einsum("jab,jb->ja", K, y)
    xs[:, _PSI] = _wrap_angle(xs[:, _PSI])
    Ps = I_KH @ P @ I_KH.transpose(0, 2, 1) + K @ R @ K.transpose(0, 2, 1)
    quad = np.einsum("ja,ja->j", y, np.linalg.solve(S, y[..., None])[..., 0])
    logl = -0.5 * (quad + np.linalg.slogdet(2 * np.pi * S)[1])
    mu = s.mu * np.exp(logl - logl.max())
    mu = MU_FLOOR + (1 - 3 * MU_FLOOR) * mu / mu.sum()  # floor keeps every model revivable
    return ImmState(xs, Ps, mu)


def imm_update_batch(x, P, mu, z, H, R, wrap: Sequence[int] = (), h=None):
    """imm_update for N tracks: x (N, 3, 7), P (N, 3, 7, 7), mu (N, 3), z (N, m).

    H is (m, 7) for a linear measurement or (N, 3, m, 7) per model; h (N, 3, m) is the predicted
    measurement (default H x); R is (m, m) or (N, m, m).
    """
    y = z[:, None, :] - (x @ H.T if h is None else h)  # (N, 3, m)
    for r in wrap:
        y[..., r] = _wrap_angle(y[..., r])
    R = R if R.ndim == 2 else R[:, None]
    HP = H @ P
    S = HP @ H.swapaxes(-1, -2) + R
    K = np.linalg.solve(S, HP).swapaxes(-1, -2)
    I_KH = np.eye(7) - K @ H
    xs = x + np.einsum("njab,njb->nja", K, y)
    xs[..., _PSI] = _wrap_angle(xs[..., _PSI])
    Ps = I_KH @ P @ I_KH.swapaxes(-1, -2) + K @ R @ K.swapaxes(-1, -2)
    quad = np.einsum("nja,nja->nj", y, np.linalg.solve(S, y[..., None])[..., 0])
    logl = -0.5 * (quad + np.linalg.slogdet(2 * np.pi * S)[1])
    mu = mu * np.exp(logl - logl.max(axis=1, keepdims=True))
    mu = MU_FLOOR + (1 - 3 * MU_FLOOR) * mu / mu.sum(axis=1, keepdims=True)
    return xs, Ps, mu


def imm_combine_batch(x, P, mu, v_min: float = 0.5):
    """imm_combine for N tracks: x (N, 3, 7), P (N, 3, 7, 7), mu (N, 3)."""
    m = np.einsum("nj,njk->nk", mu, x)
    m[:, _PSI] = np.arctan2(
        np.einsum("nj,nj->n", mu, np.sin(x[..., _PSI])), np.einsum("nj,nj->n", mu, np.cos(x[..., _PSI]))
    )
    d = x - m[:, None]
    d[..., _PSI] = _wrap_angle(d[..., _PSI])
    C = np.einsum("nj,njkl->nkl", mu, P) + np.einsum("nj,njk,njl->nkl", mu, d, d)
    m[m[:, _V] < v_min, _W] = 0.0
    return m, C


def imm_combine(s: ImmState, v_min: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    x, P = _moment_match(s.x, s.P, s.mu)
    if x[_V] < v_min:  # heading is unobservable at creep speed
        x[_W] = 0.0
    return x, P
