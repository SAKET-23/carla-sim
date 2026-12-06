import json
import statistics
import threading
import time
from dataclasses import asdict

import pytest
from hybrid_av_nodes.tick_loop import CommandMailbox, TickLoop, TickStats

from hybrid_av.types import ActuatorCommand


def make(n_steps, responder=None, timeout=0.2, warmup=0):
    applied, mb, t = [], CommandMailbox(), [0.0]

    def step(cmd):
        applied.append(cmd)
        t[0] += 0.05
        return t[0], len(applied) >= n_steps

    def publish(stamp):
        if responder:
            threading.Thread(target=responder, args=(mb, stamp)).start()

    return TickLoop(step, publish, mb, command_timeout=timeout, warmup_ticks=warmup), applied


def test_tick_loop_waits_for_matching_stamp():
    def responder(mb, stamp):
        time.sleep(0.02)
        mb.put(stamp - 0.05, ActuatorCommand(0, 0, 0))  # stale stamp: ignored
        mb.put(stamp, ActuatorCommand(0.1, 0.5, 0.0))

    loop, applied = make(3, responder)
    stats = loop.run()
    assert stats.ticks == 3 and stats.late_commands == 0
    assert applied[0] == ActuatorCommand(0.0, 0.0, 1.0) and applied[1] == ActuatorCommand(0.1, 0.5, 0.0)


def test_late_command_counted_after_warmup():
    loop, applied = make(4, responder=None, timeout=0.01, warmup=2)
    stats = loop.run()
    assert stats.late_commands == 2 and stats.warmup_ticks == 2
    assert all(c == ActuatorCommand(0.0, 0.0, 1.0) for c in applied)  # last command reused


def test_max_ticks():
    loop, _ = make(100, responder=lambda mb, s: mb.put(s, ActuatorCommand(0, 0, 0)))
    assert loop.run(max_ticks=5).ticks == 5


def _busy(seconds):  # time.sleep overshoots by ~1.5 ms on macOS
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_tick_loop_records_phases():
    mb, t = CommandMailbox(), [0.0]

    def step(cmd):
        _busy(0.003)
        t[0] += 0.05
        return t[0], t[0] > 0.5

    def publish(stamp):
        _busy(0.002)
        mb.put(stamp, ActuatorCommand(0, 0, 0))  # command ready at once

    stats = TickLoop(step, publish, mb, warmup_ticks=0).run()
    assert len(stats.step_ms) == len(stats.publish_ms) == len(stats.wait_ms) == stats.ticks
    assert abs(statistics.median(stats.step_ms) - 3) < 1
    assert abs(statistics.median(stats.publish_ms) - 2) < 1
    assert statistics.median(stats.wait_ms) < 1


def test_tick_stats_asdict_serialises():
    d = asdict(TickStats())
    assert d["step_ms"] == d["publish_ms"] == d["wait_ms"] == []
    json.dumps(asdict(make(3, lambda mb, s: mb.put(s, ActuatorCommand(0, 0, 0)))[0].run()))


def make_late(n_steps, k, respond_on=(), stop=None):
    """Late-stop loop; ticks in `respond_on` (1-based index of the tick whose command is awaited) get a real command."""
    applied, mb, t = [], CommandMailbox(), [0.0]

    def step(cmd):
        applied.append(cmd)
        t[0] += 0.05
        return t[0], len(applied) >= n_steps

    def publish(stamp):
        if len(applied) in respond_on:
            mb.put(stamp, ActuatorCommand(0.3, 0.5, 0.0))

    return TickLoop(
        step, publish, mb, command_timeout=0.01, warmup_ticks=0, late_stop_after=k, stop=stop
    ), applied


def test_tick_loop_applies_stop_after_k_late():
    loop, applied = make_late(7, 3, stop=lambda last: ActuatorCommand(0.0, 0.0, 0.5))
    stats = loop.run()
    assert [c.brake for c in applied] == [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]  # stop from the 4th tick
    assert stats.late_commands == 7


def test_tick_loop_unchanged_when_not_late():
    loop, applied = make_late(5, 3, respond_on={1, 2, 3, 4, 5}, stop=lambda last: 1 / 0)
    stats = loop.run()
    assert stats.late_commands == 0 and applied[1:] == [ActuatorCommand(0.3, 0.5, 0.0)] * 4


def test_tick_loop_default_off_matches_existing_behaviour():
    loop, applied = make_late(6, 0, stop=lambda last: 1 / 0)
    loop.run()
    assert all(c == ActuatorCommand(0.0, 0.0, 1.0) for c in applied)


def test_tick_loop_resumes_on_real_command():
    loop, applied = make_late(9, 3, respond_on={6}, stop=lambda last: ActuatorCommand(0.0, 0.0, 0.5))
    stats = loop.run()
    assert applied[5] == ActuatorCommand(0.0, 0.0, 0.5)  # still stopping when the 6th command arrives
    assert applied[6] == ActuatorCommand(0.3, 0.5, 0.0)  # applied on the next tick
    assert applied[7] == applied[8] == ActuatorCommand(0.3, 0.5, 0.0)  # streak reset: reuse last, no stop
    assert stats.late_commands == 8


def test_bridge_stop_steering_rate_limited_and_brake_for_decel():
    from hybrid_av.safety.fallback import FallbackConfig, bridge_stop

    cfg, last = FallbackConfig(), ActuatorCommand(0.8, 0.4, 0.0)
    a = bridge_stop(last, 10.0, 2.4, 0.05, cfg)
    assert 0.0 < a.steer < 0.8 and a.throttle == 0.0 and a.brake > 0.0
    b = bridge_stop(a, 10.0, 2.4, 0.05, cfg)
    assert abs(a.steer - 0.8) == pytest.approx(abs(b.steer - a.steer))  # constant rate towards straight
    c = ActuatorCommand(0.001, 0.0, 0.0)
    assert bridge_stop(c, 10.0, 2.4, 0.05, cfg).steer == 0.0  # lands on straight, no overshoot
    assert bridge_stop(last, 10.0, 4.0, 0.05, cfg).brake > a.brake  # more decel, more brake
