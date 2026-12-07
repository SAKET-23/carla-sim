import itertools
from pathlib import Path

import yaml
from hybrid_av_nodes.supervisor_core import SupervisorCore

from hybrid_av.types import EgoState

ROOT = Path(__file__).resolve().parents[4]
SUP = yaml.safe_load((ROOT / "configs/safety/supervisor.yaml").read_text())
ODD = yaml.safe_load((ROOT / "configs/safety/odd.yaml").read_text())
DT = 0.05


def make(mode="l3", reaction=None, **cfg):
    c = SupervisorCore(mode, {**SUP, **cfg}, ODD, dt=DT, driver_reaction_s=reaction)
    c.on_ego(EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0), 0.1)
    return c


def run(c, ticks, beat=("camera",), dead=(), start=0):
    """One /clock per tick; each name in `beat` reports each tick; returns the steps that fired."""
    out = []
    for k in range(start, start + ticks):
        t = k * DT
        out.append(c.on_clock(t))  # /clock first within a tick
        for n in beat:
            c.on_health(n, t)
        for n in dead:
            c.on_health(f"{n}:DEAD", t)
        assert c.on_clock(t) is None  # same tick again: must not step twice
    return [o for o in out if o is not None]


def test_steps_every_second_tick_once():
    c = make()
    fired = []
    for k in range(40):
        fired.append(c.on_clock(k * DT))
        fired.append(c.on_clock(k * DT))
    assert sum(f is not None for f in fired) == 20  # 2 s at 10 Hz


def test_no_step_before_first_ego():
    c = SupervisorCore("l3", SUP, ODD, dt=DT)
    assert c.on_clock(0.0) is None


def test_planner_dead_row_is_mrm_immediate():
    c = make()
    run(c, 10)
    odd, sup = run(c, 4, dead=("planner_node",), start=10)[-1]
    assert sup.state == "MRM_IMMEDIATE" and "planner_dead" in sup.cause
    assert odd.inside


def test_silent_camera_is_tor_in_l3_with_countdown():
    c = make("l3")
    run(c, 20)  # camera beats until t = 0.95
    outs = run(c, 40, beat=(), start=20)
    tor = [s for _, s in outs if s.state == "TOR"]
    assert tor and tor[0].cause.startswith("camera_lost") and tor[0].tor_remaining == 10.0
    assert [round(a.tor_remaining - b.tor_remaining, 6) for a, b in itertools.pairwise(tor)] == [0.1] * (
        len(tor) - 1
    )


def test_silent_camera_is_degraded_in_l4_not_odd_exit():
    c = make("l4")
    run(c, 20)
    odd, sup = run(c, 40, beat=(), start=20)[-1]
    assert odd.inside and (sup.state, sup.speed_scale) == ("DEGRADED", 0.7)


def test_sensor_that_never_reported_is_not_a_fault():
    c = make("l3")
    assert {s.state for _, s in run(c, 40, beat=())} == {"NOMINAL"}


def test_scripted_driver_takes_over_after_tor():
    c = make("l3", reaction=1.5)
    run(c, 20)
    states = [s.state for _, s in run(c, 120, beat=(), start=20)]
    assert "TOR" in states and states[-1] == "MANUAL" and "MRM" not in states


def test_loc_sigma_feeds_odd():
    c = make("l3")
    c.on_ego(EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0), 0.6)
    odd, sup = run(c, 6)[-1]
    assert "localisation" in odd.violated and sup.state == "TOR"


def test_deadline_misses_in_100_ticks_exit_odd():
    c = make("l3")
    c.on_health("mpc_node", 0.0, 10)  # baseline: earlier misses do not count
    run(c, 4)
    for k, n in enumerate((11, 12, 13, 14, 15)):  # 5 new misses
        c.on_health("mpc_node", 0.2 + k * DT, n)
    odd, sup = run(c, 4, start=6)[-1]
    assert "compute" in odd.violated and sup.state == "TOR"


def test_old_deadline_misses_age_out():
    c = make("l3")
    c.on_health("mpc_node", 0.0, 0)
    c.on_health("mpc_node", 0.0, 5)
    assert run(c, 4)[-1][1].state == "TOR"
    c2 = make("l3")
    c2.on_health("mpc_node", 0.0, 0)
    c2.on_health("mpc_node", 0.0, 5)
    assert "compute" not in run(c2, 4, start=100)[-1][0].violated


def _flagged(mode, row):
    c = make(mode)
    for k in range(40):
        t = k * DT
        c.on_clock(t)
        c.on_health("camera", t)
        c.on_health("lidar", t)
        if k >= 10:
            c.on_health(row, t)  # the watchdog repeats the row every tick while flagged
    return c.sup.state


def test_frozen_rows_reach_the_supervisor():
    for row, l3, l4 in (("camera_front:frozen", "TOR", "DEGRADED"), ("lidar:frozen", "TOR", "MRM"),
                        ("camera:stale", "TOR", "DEGRADED")):  # fmt: skip
        assert (_flagged("l3", row), _flagged("l4", row)) == (l3, l4), row
