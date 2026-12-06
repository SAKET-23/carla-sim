import math

import pytest
import yaml
from hybrid_av_nodes.health import DEADLINES, HealthReporter, HealthStats


def test_first_call_has_nan_period():
    assert math.isnan(HealthStats(10).record(0.0, 0.001)[0])


def test_period_and_compute_from_two_calls():
    s = HealthStats(10)
    s.record(0.0, 0.004)
    period, compute, _ = s.record(0.05, 0.052)
    assert period == pytest.approx(50.0, abs=1e-6) and compute == pytest.approx(2.0, abs=1e-6)


def test_deadline_misses_count_only_over_budget():
    s = HealthStats(10)
    assert [s.record(i, i + c / 1e3)[2] for i, c in enumerate((9, 11, 12))] == [0, 1, 2]


def test_excluded_time_not_counted():
    assert HealthStats(10).record(0.0, 0.008, excluded_s=0.006)[1] == pytest.approx(2.0, abs=1e-6)


def test_reporter_emits_one_report_per_call():
    out = []
    r = HealthReporter("n", 10, lambda *a: out.append(a))
    with r.measure("s1"):
        pass
    with r.measure("s2") as c:
        c.exclude(0.0)
    assert [(o[0], o[1]) for o in out] == [("s1", "n"), ("s2", "n")]


def test_exception_in_block_still_reports_and_reraises():
    out = []
    r = HealthReporter("n", 10, lambda *a: out.append(a))
    with pytest.raises(ValueError), r.measure("s"):
        raise ValueError
    assert len(out) == 1


def test_deadlines_yaml_has_every_node():
    d = yaml.safe_load(DEADLINES.read_text())
    assert set(d) == {"carla_bridge", "litesim_node", "segmentation_node", "detection_node", "tracker_node",
                      "mpc_node", "policy_node", "localization_node", "prediction_node", "mapping_node", "stereo_node", "thermal_node"}  # fmt: skip
