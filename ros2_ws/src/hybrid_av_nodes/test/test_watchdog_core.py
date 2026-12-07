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
