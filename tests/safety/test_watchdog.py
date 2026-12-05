from pathlib import Path

from hybrid_av.safety.watchdog import NodeSpec, Watchdog, load_specs

CONFIG = Path(__file__).resolve().parents[2] / "configs/safety/watchdog.yaml"
SPEC = NodeSpec("n", "/t", 1, 10.0, True)


def run(wd, ticks, answered):
    for k in ticks:
        if answered(k):
            wd.on_output("n", k)
        wd.on_tick_released(k)


def test_state_machine_ok_degraded_dead():
    wd = Watchdog([SPEC])
    run(wd, range(3), lambda k: True)
    assert wd.states() == {"n": "OK"}
    run(wd, [3], lambda k: False)
    assert wd.states()["n"] == "DEGRADED"
    run(wd, [4, 5], lambda k: False)
    assert wd.states()["n"] == "DEAD"


def test_slow_ticks_not_dead():
    wd = Watchdog([SPEC])
    run(wd, range(50), lambda k: True)  # wall time between releases is not an input
    assert wd.states() == {"n": "OK"}


def test_missed_one_tick_degraded_not_dead():
    wd = Watchdog([SPEC])
    run(wd, range(3), lambda k: True)
    run(wd, [3], lambda k: False)
    assert wd.states()["n"] == "DEGRADED"
    wd.on_output("n", 4)
    wd.on_tick_released(4)
    assert wd.states()["n"] == "OK"


def test_three_missed_ticks_dead_then_recovers_to_ok_after_output():
    wd = Watchdog([SPEC])
    run(wd, range(2), lambda k: True)
    run(wd, range(2, 5), lambda k: False)
    assert wd.states()["n"] == "DEAD"
    wd.on_output("n", 5)
    assert wd.states()["n"] == "OK"


def test_deadline_misses_3_of_10_degraded():
    wd = Watchdog([SPEC])
    for i in range(10):
        wd.on_health("n", 20.0 if i in (1, 4) else 1.0, 0)
    assert wd.states()["n"] == "OK"
    wd.on_health("n", 20.0, 0)
    assert wd.states()["n"] == "DEGRADED"  # misses at 4, 10, 11 of the last 10
    for _ in range(10):
        wd.on_health("n", 1.0, 0)
    assert wd.states()["n"] == "OK"


def test_period_ticks_skips_off_ticks():
    wd = Watchdog([NodeSpec("n", "/t", 2, 10.0, True)])
    wd.on_output("n", 0)
    for k in range(6):
        if k % 2 == 0:
            wd.on_output("n", k)
        wd.on_tick_released(k)
    assert wd.states()["n"] == "OK"


def test_config_lists_critical_nodes():
    specs = {s.node: s for s in load_specs(CONFIG)}
    crit = {"localization_node", "mpc_node", "planner_node", "detection_node", "tracker_node"}
    assert crit <= {n for n, s in specs.items() if s.critical}
    assert all(20 / s.period_ticks >= 10 for s in specs.values() if s.node in crit)


def test_never_started_node_dead_after_grace_ok_before():
    wd = Watchdog([SPEC], startup_grace_ticks=10)
    for k in range(10):
        wd.on_tick_released(k)
    assert wd.states() == {"n": "OK"}
    wd.on_tick_released(10)
    assert wd.states() == {"n": "DEAD"}
    wd.on_output("n", 11)
    assert wd.states() == {"n": "OK"}
