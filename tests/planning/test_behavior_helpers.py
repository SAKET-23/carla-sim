import numpy as np
import pytest

from hybrid_av.planning.behavior import BehaviorConfig, G, gap_ok, rss_gap_required, ttc
from hybrid_av.types import EgoState, Hypothesis, ObjectClass, PredictedObject

T31 = np.arange(31) * 0.1
RSS, SIMPLE = BehaviorConfig(), BehaviorConfig(gap_rule="simple")


def ego(v=10.0):
    return EgoState(0.0, 0.0, 0.0, 0.0, v, 0.0, 0.0)


def obj(x0, v, prob=1.0, tid=1):
    return PredictedObject(
        tid,
        ObjectClass.CAR,
        (4.5, 1.9, 1.5),
        (Hypothesis(prob, x0 + v * T31, np.zeros(31), np.zeros(31), np.zeros(31)),),
    )


def with_hyps(*hs):
    return PredictedObject(1, ObjectClass.CAR, (4.5, 1.9, 1.5), tuple(o.hypotheses[0] for o in hs))


def test_rss_gap_matches_hand_calculation():
    # v_r=10, v_f=8, rho=1, a=2, b_min=3, b_max=6: 10*1 + 0.5*2*1 + (10+2)^2/(2*3) - 8^2/(2*6) = 10 + 1 + 24 - 5.3333
    assert rss_gap_required(10.0, 8.0) == pytest.approx(29.6667, abs=1e-3)


def test_rss_gap_both_stopped_is_response_term():
    assert rss_gap_required(0.0, 0.0) == pytest.approx(1.0 + 4.0 / 6.0, abs=1e-6)


def test_simple_gap_rule_follower_slower_returns_d_min_only():
    half = (4.5 + 4.7) / 2
    f = lambda gap: gap_ok(ego(10.0), None, obj(-(gap + half), 5.0), 0.0, SIMPLE)
    assert f(5.01) and not f(4.99)  # follower at 5 m/s behind the ego at 10 m/s: only d_min = 5 m


def test_gap_ok_uses_predicted_positions_not_current():
    f = obj(-120.0, 20.0)  # far now, closing at 10 m/s
    assert gap_ok(ego(), None, f, 0.0, RSS)
    assert not gap_ok(ego(), None, f, 3.0, RSS)


def test_gap_ok_uses_worst_hypothesis():
    far, near = obj(60.0, 10.0), obj(14.0, 10.0)
    assert not gap_ok(ego(), with_hyps(far, obj(14.0, 10.0, prob=0.3)), None, 0.0, RSS)
    assert gap_ok(ego(), with_hyps(far, obj(14.0, 10.0, prob=0.1)), None, 0.0, RSS)  # below prob_min: ignored
    assert not gap_ok(ego(), near, None, 0.0, RSS)


def test_ttc_inf_when_opening():
    assert ttc(10.0, -1.0) == float("inf") and ttc(10.0, 0.0) == float("inf")
    assert ttc(10.0, 2.0) == 5.0


def test_rss_b_scales_with_mu_hat():
    mu, bmin, bmax = (
        0.35,
        0.7 * 0.35 * G,
        0.35 * G,
    )  # b_min cautious (0.7 mu g), b_max the lead's true limit (mu g)
    dry, wet = rss_gap_required(15.0, 5.0), rss_gap_required(15.0, 5.0, mu_hat=mu)
    assert wet > dry  # follower of a slower car
    assert wet == rss_gap_required(15.0, 5.0, b_min=bmin, b_max=bmax)
    assert bmin <= 0.7 * mu * G and bmax == mu * G
    assert rss_gap_required(15.0, 5.0, mu_hat=1.0) == rss_gap_required(15.0, 5.0)
