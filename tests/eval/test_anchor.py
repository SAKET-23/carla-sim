import os
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.eval.anchor import classify, fit_anchor, inject
from hybrid_av.eval.ate import ate_first_m, ate_rmse

V, DT = 6.65, 0.05
TRACE = Path(
    os.environ.get(
        "G3_TRACE_NPZ",
        Path(__file__).resolve().parents[2] / "results/carla/g3/showcase/runs/nominal_route0/trace.npz",
    )
)


def straight(heading_deg=0.0, n=3000 // 20):
    h = np.deg2rad(heading_deg)
    s = np.arange(n) * V * DT
    return np.c_[s * np.cos(h), s * np.sin(h)]


def test_fit_recovers_yaw():
    gt = straight()
    f = fit_anchor(inject(gt, dyaw=0.006), gt)
    assert abs(f.dyaw_rad - 0.006) < 1e-4
    assert classify(f) == "yaw"


def test_fit_recovers_along_offset():
    gt = straight()
    f = fit_anchor(inject(gt, d_along=0.337), gt)
    assert abs(f.d_along - 0.337) < 1e-3
    assert classify(f) == "pos"


def test_constant_lag_cancels():
    gt = straight()
    assert fit_anchor(inject(gt, lag_ticks=1), gt).resid_total < 0.01


def test_clean_input_is_none():
    gt = straight()
    assert classify(fit_anchor(gt.copy(), gt)) == "none"


def test_yaw_wrap_near_pi():
    a = fit_anchor(inject(straight(179.97), dyaw=0.006), straight(179.97))
    b = fit_anchor(inject(straight(0.0), dyaw=0.006), straight(0.0))
    assert abs(a.dyaw_rad - b.dyaw_rad) < 1e-6


@pytest.fixture(scope="module")
def trace():
    if not TRACE.exists():
        pytest.skip(f"{TRACE} not on disk (set G3_TRACE_NPZ)")
    return np.load(TRACE)


def test_trace_summary_rejects_yaw(trace):
    gt = np.c_[trace["x"], trace["y"]]
    est = inject(gt, dyaw=0.0061, anchor=5)
    assert abs(ate_first_m(est, gt) - 0.347) < 0.01
    full = ate_rmse(est, gt, align=False)
    assert abs(full - 0.906) < 0.02 and full > 0.447


def test_trace_summary_fits_one_tick_offset(trace):
    gt = np.c_[trace["x"], trace["y"]]
    est = inject(gt, d_along=0.337, anchor=5)
    assert abs(ate_first_m(est, gt) - 0.337) < 0.005
    assert ate_first_m(est, gt, align=True) < 0.005
    assert ate_rmse(est, gt, align=False) < 0.447
