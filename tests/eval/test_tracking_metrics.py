import numpy as np
import pytest
from scipy.stats import chi2

pytest.importorskip("trackeval")

from hybrid_av.eval.tracking_metrics import (
    model_switch_latency,
    nis_nees,
    to_trackeval,
    tracking_scores,
)


def _frame(ids, xy, cls=None):
    ids = np.asarray(ids, dtype=int)
    return (
        ids,
        np.zeros(len(ids), int) if cls is None else np.asarray(cls),
        np.asarray(xy, float).reshape(-1, 2),
    )


def _line(n_frames=10, n_obj=3):
    return [_frame(range(n_obj), [[10.0 * k, 0.1 * t] for k in range(n_obj)]) for t in range(n_frames)]


def test_perfect_tracking_scores_one():
    s = tracking_scores(_line(), _line())
    assert (
        s["HOTA"] == pytest.approx(1.0)
        and s["MOTA"] == pytest.approx(1.0)
        and s["IDF1"] == pytest.approx(1.0)
    )


def test_one_id_switch_counted():
    gt = [_frame([0], [[0.0, 0.0]]) for _ in range(10)]
    pred = [_frame([7 if t < 5 else 8], [[0.0, 0.0]]) for t in range(10)]
    assert tracking_scores(gt, pred)["IDSW"] == 1


def test_hota_hand_case():
    gt = _line()
    # object 2 is predicted only in frames 0-4: TP 25 of 30 gt dets, AssA = (20 + 5*0.5) / 25
    pred = [f if t < 5 else (f[0][:2], f[1][:2], f[2][:2]) for t, f in enumerate(_line())]
    s = tracking_scores(gt, pred)
    assert s["DetA"] == pytest.approx(25 / 30)
    assert s["AssA"] == pytest.approx(0.9)
    assert s["HOTA"] == pytest.approx(np.sqrt(25 / 30 * 0.9))


def test_class_mismatch_never_matches():
    d = to_trackeval([_frame([0], [[0, 0]], [0])], [_frame([0], [[0, 0]], [1])])
    assert d["similarity_scores"][0][0, 0] == 0.0


def test_similarity_is_one_minus_d_over_4():
    d = to_trackeval([_frame([0], [[0, 0]])], [_frame([5], [[1.0, 0]])])
    assert d["similarity_scores"][0][0, 0] == pytest.approx(0.75)
    assert d["tracker_ids"][0][0] == 0  # remapped to 0..n-1
    far = to_trackeval([_frame([0], [[0, 0]])], [_frame([5], [[9.0, 0]])])
    assert far["similarity_scores"][0][0, 0] == 0.0


def test_nis_bounds():
    r = nis_nees(np.array([1.0]), np.array([1.0]), dof=2)
    assert (r["lo"], r["hi"]) == pytest.approx((0.0506, 7.378), abs=1e-3)
    assert (r["lo"], r["hi"]) == pytest.approx(chi2.interval(0.95, 2))
    assert r["share_inside_nis"] == 1.0


def test_model_switch_latency():
    t = np.arange(0, 3, 0.1)
    mu = np.zeros((len(t), 3))
    mu[:, 0] = 1.0
    mu[t >= 1.4, 2] = 0.8
    assert model_switch_latency(mu, t, 1.0, 2) == pytest.approx(0.4)
    assert model_switch_latency(mu, t, 1.0, 1) == np.inf
