import importlib.util

import numpy as np

_spec = importlib.util.spec_from_file_location("a4r", "scripts/a4_fast_rehearsal.py")
a4r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a4r)


def test_scenario_matches_wet_curve_fast_design():
    sc = a4r.fast_scenario(9931)
    assert sc.ego_start_speed == float(np.random.default_rng(9931).uniform(12, 14))
    assert [z.mu for z in sc.friction_zones] == [0.35]
    assert np.isclose(np.max(sc.route.speed_limit), 13.89)


def test_report_rows_counts_and_pvalues():
    fail = {"base": [True] * 4, "edited": [False, False, False, True], "random": [True] * 4}
    txt = a4r.report([1, 2, 3, 4], fail)
    assert "edited: 3/4 pass" in txt and "base: 0/4 pass" in txt and "p = 0.25" in txt
