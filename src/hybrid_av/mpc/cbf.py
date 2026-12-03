"""Discrete control barrier function rows (control-1 task 3)."""

import numpy as np


def cbf_rows(rows: np.ndarray, gamma: float = 0.3) -> np.ndarray:
    """Discrete CBF h_{k+1} >= (1 - gamma) h_k on half-plane rows (N, J, 3) [a, b, c] (a.p <= c, h = c - a.p).
    Returns (N-1, J, 5): [a_{k+1}, b_{k+1}, -(1-gamma) a_k, -(1-gamma) b_k, c_{k+1} - (1-gamma) c_k], i.e.
    coefficients on p_{k+1} and p_k. Unless both rows are used (not [0, 0, 1]) the row is neutral [0, 0, 0, 0, 1]."""
    cur, nxt = rows[:-1], rows[1:]
    out = np.empty((len(cur), rows.shape[1], 5))
    out[..., 0:2] = nxt[..., 0:2]
    out[..., 2:4] = -(1.0 - gamma) * cur[..., 0:2]
    out[..., 4] = nxt[..., 2] - (1.0 - gamma) * cur[..., 2]
    used = lambda r: (r[..., 0] != 0.0) | (r[..., 1] != 0.0)
    out[~(used(cur) & used(nxt))] = [0.0, 0.0, 0.0, 0.0, 1.0]
    return out
