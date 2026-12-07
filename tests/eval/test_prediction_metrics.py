import numpy as np
import pytest

from hybrid_av.eval.prediction_metrics import (
    ade_fde,
    calibration,
    min_ade_fde,
    miss_rate,
    planner_false_negative,
)

T = 31


def _traj(speed=1.0, y=0.0):
    t = np.linspace(0, 3, T)
    return np.stack([speed * t, np.full(T, y)], -1)


def test_zero_error_perfect_prediction():
    gt = np.stack([_traj(), _traj(2.0)])
    r = ade_fde(gt, gt)
    assert all(v == 0.0 for h in r.values() for v in h.values())
    assert set(r) == {1.0, 2.0, 3.0}
    assert all(v == 0.0 for h in min_ade_fde(gt[:, None], gt).values() for v in h.values())


def test_ade_fde_constant_offset():
    gt = _traj()[None]
    r = ade_fde(gt + np.array([0.0, 2.0]), gt)
    assert r[3.0]["fde"] == pytest.approx(2.0) and r[1.0]["ade"] == pytest.approx(2.0)


def test_miss_rate_hand_case():
    gt = np.stack([_traj(), _traj()])
    best = gt + np.array([[[1.0, 0.0]], [[3.0, 0.0]]])  # minFDE 1.0 and 3.0
    pred = np.stack([best, best + 10.0], 1)  # (N, K=2, T, 2); second mode is far
    assert miss_rate(pred, gt, thresh_m=2.0) == pytest.approx(0.5)
    assert min_ade_fde(pred, gt)[3.0]["fde"] == pytest.approx(2.0)


def test_false_negative_hand_case():
    ego = _traj(1.0)
    hit = _traj(1.0, 0.5)  # conflicts with ego
    far = _traj(1.0, 30.0)
    gt = [hit, hit, far, far]
    preds = [
        [(0.9, hit)],  # flagged
        [(0.1, hit), (0.9, far)],  # conflicting mode below p_min: missed
        [(0.6, far)],  # no conflict, quiet
        [(0.5, hit)],  # false alarm
    ]
    r = planner_false_negative(ego, preds, gt)
    assert r["false_negative_rate"] == pytest.approx(0.5)
    assert r["false_alarm_rate"] == pytest.approx(0.5)


def test_calibration_perfect_probabilities():
    p = np.repeat([0.0, 1.0], 50)
    r = calibration(p, p.astype(bool))
    assert r["brier"] == 0.0 and r["nll"] == pytest.approx(0.0, abs=1e-9)
    assert all(abs(b["mean_p"] - b["freq"]) < 1e-12 for b in r["bins"])
