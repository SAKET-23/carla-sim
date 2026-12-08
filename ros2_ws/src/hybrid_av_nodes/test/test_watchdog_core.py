from hybrid_av_nodes.watchdog_core import WatchdogCore

from hybrid_av.safety.watchdog import NodeSpec


def test_clock_and_reports_drive_states():
    c = WatchdogCore([NodeSpec("n", "/t", 1, 10.0, True)], dt=0.05)
    for k in range(6):
        c.on_clock(k * 0.05)  # releases tick k-1
        if k < 2:
            c.on_report("n", k * 0.05, 1.0, 0)
    assert c.states()["n"] == "DEAD"  # ticks 1..3 released unanswered
    c.on_report("n", 0.25, 1.0, 0)
    assert c.states()["n"] == "OK"


def test_unknown_node_ignored():
    c = WatchdogCore([NodeSpec("n", "/t", 1, 10.0, True)], dt=0.05)
    c.on_report("n:OK", 0.0, 0.0, 0)  # the watchdog's own table rows come back on the topic
    assert c.states() == {"n": "OK"}


def test_watch_list_drops_other_rows_and_rejects_unknown():
    import pytest

    specs = [NodeSpec("a", "/t", 1, 10.0, True), NodeSpec("b", "/t", 1, 10.0, True)]
    c = WatchdogCore(specs, dt=0.05, watch=["a"])
    for k in range(8):
        c.on_clock(k * 0.05)  # "b" never reports: it would be DEAD if watched
    assert set(c.states()) == {"a"}
    with pytest.raises(ValueError, match="nope"):
        WatchdogCore(specs, watch=["a", "nope"])
    with pytest.raises(ValueError, match="identifiers"):
        WatchdogCore(specs, watch=["a\n...\n"])
