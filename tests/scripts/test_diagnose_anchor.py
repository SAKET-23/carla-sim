import importlib.util
from pathlib import Path

import numpy as np

from hybrid_av.eval.anchor import inject, replay_core

_SPEC = importlib.util.spec_from_file_location(
    "diagnose_anchor", Path(__file__).resolve().parents[2] / "scripts/diagnose_anchor.py"
)
da = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(da)

V, DT = 6.65, 0.05


def test_shift_scan_finds_one_tick():
    s = np.arange(150) * V * DT
    gt = np.c_[s, np.zeros_like(s)]
    res = da.diagnose(inject(gt, d_along=V * DT), gt, DT)
    assert abs(res["best_k"]) == 1
    assert abs(res["d_along_over_tick"] - 1) < 0.05


def test_replay_core_in_order_is_exact():
    n = 60
    t = np.arange(n) * DT
    x, y, psi = t * V, 0.1 * t, np.full(n, 0.2)
    gt = [(ti, ti, xi, yi, p) for ti, xi, yi, p in zip(t, x, y, psi)]  # (recv, stamp, x, y, yaw)
    od = [(ti + 1e-3, ti, xi, yi, p) for ti, xi, yi, p in zip(t, x, y, psi)]
    out = replay_core(gt, od)
    assert out.shape == (n, 3)
    assert np.abs(out[:, 1:] - np.c_[x, y]).max() < 1e-9


def test_replay_core_ignores_receive_order():
    n = 60
    t = np.arange(n) * DT
    x, y, psi = t * V, 0.1 * t, np.full(n, 0.2)
    gt = [(ti + 1e-3, ti, xi, yi, p) for ti, xi, yi, p in zip(t, x, y, psi)]
    od = [(ti, ti, xi, yi, p) for ti, xi, yi, p in zip(t, x, y, psi)]  # odom received before its ground truth
    out = replay_core(gt, od)
    assert len(out) >= n - 1
    k = np.rint(out[:, 0] / DT).astype(int)
    assert np.abs(out[:, 1:] - np.c_[x, y][k]).max() < 1e-9
