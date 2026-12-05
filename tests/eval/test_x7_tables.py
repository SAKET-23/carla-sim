import pytest

from hybrid_av.eval.benchmark import family_table, wilson_interval

COLUMNS = (
    "family", "mode", "n", "pass", "at-fault", "unavoidable", "min TTC", "peak decel", "peak jerk",
    "time in state", "detection p50/max", "MRM stop", "MRM lateral",
)  # fmt: skip


def _row(seed, ok=True, at_fault=0, unavoidable=0, **kw):
    r = {
        "family": "lead_hard_brake", "mode": "l4", "seed": seed, "fault": None, "success": ok, "at_fault": at_fault,
        "unavoidable": unavoidable, "min_ttc": 2.0, "peak_decel": 4.0, "peak_jerk": 6.0,
        "states": {"NOMINAL": 10.0, "MRM": 2.0}, "detection": {"camera:dropout": 0.2}, "mrm_stop": 30.0, "mrm_lateral": 0.1,
    }  # fmt: skip
    return r | kw


def test_wilson_interval_45_of_50():
    lo, hi = wilson_interval(45, 50)
    assert lo == pytest.approx(0.786, abs=0.002)
    assert hi == pytest.approx(0.957, abs=0.002)


def test_wilson_interval_edges():
    assert wilson_interval(0, 50)[0] == 0.0
    assert wilson_interval(50, 50)[1] == 1.0


def test_family_table_columns():
    rows = [_row(i, ok=i < 8, at_fault=int(i == 9), unavoidable=int(i == 8)) for i in range(10)]
    lines = family_table(rows).splitlines()
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert all(any(c in h for h in head) for c in COLUMNS)
    body = lines[2]
    assert "8/10" in body and "[" in body  # pass rate carries an interval
    assert "1/10" in body  # at-fault rate
    assert "0.2/0.2" in body  # detection p50/max
    assert "NOMINAL 10.0" in body
