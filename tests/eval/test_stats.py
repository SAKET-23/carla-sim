import numpy as np
import scipy.stats

from hybrid_av.eval.stats import holm, mcnemar_exact, paired_bootstrap_ci, wilcoxon_paired, wilson_ci


def test_wilson_textbook():
    assert wilson_ci(0, 10)[0] == 0.0 and abs(wilson_ci(5, 10)[0] - 0.2366) < 1e-3
    assert abs(wilson_ci(5, 10)[1] - 0.7634) < 1e-3


def test_mcnemar_exact_textbook():  # 2 vs 10 discordant pairs -> p = 2*P(X<=2 | n=12, 0.5) = 0.0386
    a = [1] * 2 + [0] * 10 + [1] * 20
    b = [0] * 2 + [1] * 10 + [1] * 20
    assert abs(mcnemar_exact(a, b) - 0.03857) < 1e-4


def test_holm_textbook():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_wilcoxon_matches_scipy():
    a, b = np.arange(1.0, 13), np.array([2, 1, 5, 3, 9, 4, 2, 8, 7, 12, 3, 6.5])
    assert abs(wilcoxon_paired(a, b) - scipy.stats.wilcoxon(a, b).pvalue) < 1e-12


def test_paired_bootstrap_contains_true_shift():
    rng = np.random.default_rng(1)
    x = rng.normal(70, 10, 40)
    m, lo, hi = paired_bootstrap_ci(x + 5 + rng.normal(0, 2, 40), x, seed=0)
    assert lo < 5 < hi and lo < m < hi and 0.1 < hi - lo < 3


def test_mcnemar_all_concordant_is_one():
    assert mcnemar_exact([1, 0, 1], [1, 0, 1]) == 1.0
