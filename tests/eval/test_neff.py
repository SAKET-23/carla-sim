import numpy as np
import pytest

pytest.importorskip("trackeval")  # eval extra

from hybrid_av.eval.tracking_metrics import nees_inside_neff


def _ar1_nees(rng, n=200, dof=4, rho=0.95):
    e = np.zeros(dof)
    out = []
    for _ in range(n):
        e = rho * e + np.sqrt(1 - rho**2) * rng.normal(size=dof)
        out.append(e @ e)
    return np.array(out)


def test_neff_rule_fixes_autocorrelated_nees():
    series = [_ar1_nees(np.random.default_rng(s)) for s in range(100)]
    plain = np.mean([nees_inside_neff(v, 4, correct=False) for v in series])
    corrected = np.mean([nees_inside_neff(v, 4) for v in series])
    # sample rho is biased low at N=200, so the corrected share sits a little under 0.95
    assert plain < 0.5 and corrected >= 0.85


def test_neff_rule_matches_plain_for_white_series():
    v = np.random.default_rng(0).chisquare(4, size=500)
    assert nees_inside_neff(v, 4) == nees_inside_neff(v, 4, correct=False)
