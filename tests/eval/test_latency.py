import pytest

from hybrid_av.eval.latency import HealthRow, latency_table


def row(node, stamp, recv_ms, compute=1.0, period=50.0, misses=0):
    return HealthRow(node, stamp, int(recv_ms * 1e6), period, compute, misses)


def test_compute_percentiles_known():
    rows = [row("a", i, i, compute=float(i)) for i in range(1, 101)]
    n = latency_table(rows, ["a"], {"a": 50.0})["nodes"]["a"]
    assert n["compute_p50_ms"] == pytest.approx(50.5)
    assert n["compute_p99_ms"] == pytest.approx(99.01)
    assert n["rate_hz"] == pytest.approx(20.0)
    assert n["share_over_budget"] == pytest.approx(0.5)


def test_stage_latency_joins_on_stamp():
    rows = [row("a", s, s * 50.0) for s in range(10)]
    rows += [row("b", s, s * 50.0 + 7.0) for s in range(10) if s >= 6]
    st = latency_table(rows, ["a", "b"], {})["stages"]["a->b"]
    assert st["stage_p50_ms"] == pytest.approx(7.0)
    assert st["unmatched"] == 6


@pytest.mark.parametrize(("lat", "ok"), [(79.0, True), (81.0, False)])
def test_end_to_end_flag_80ms(lat, ok):
    rows = [row("a", s, s * 100.0) for s in range(20)] + [row("b", s, s * 100.0 + lat) for s in range(20)]
    e = latency_table(rows, ["a", "b"], {})["end_to_end"]
    assert e["within_80ms_p99"] is ok


def test_first_receive_per_stamp_wins():
    rows = [row("a", 0, 0.0), row("a", 0, 100.0), row("b", 0, 7.0)]
    st = latency_table(rows, ["a", "b"], {})["stages"]["a->b"]
    assert st["stage_p50_ms"] == pytest.approx(7.0)
