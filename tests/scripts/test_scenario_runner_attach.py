import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "scenario_runner_attach", Path(__file__).resolve().parents[2] / "scripts/scenario_runner_attach.py"
)
sr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sr)


class FakeWorld:
    def __init__(self):
        self.frame = 0

    def tick(self):
        self.frame += 1
        return self.frame


def bridge(w):
    return w.tick()


def scenario_runner(w):
    return w.tick()


def test_sr_wrapper_logs_tick_callers():
    w = FakeWorld()
    log = sr.TickLog(w)
    bridge(w)
    scenario_runner(w)
    bridge(w)
    assert [(e["caller"].split(":")[-1], e["frame"]) for e in log.entries] == [
        ("bridge", 1), ("scenario_runner", 2), ("bridge", 3)
    ]  # fmt: skip


def test_verdict_keep_only_without_foreign_ticks_or_gaps():
    ok = [{"caller": "b.py:bridge", "frame": f} for f in range(1, 6)]
    assert sr.verdict(ok, start_frame=2, owner="bridge") == "keep"
    foreign = ok[:3] + [{"caller": "sr.py:scenario_runner", "frame": 4}] + ok[3:]
    assert sr.verdict(foreign, start_frame=2, owner="bridge") == "reject"
    gap = [e for e in ok if e["frame"] != 4]
    assert sr.verdict(gap, start_frame=2, owner="bridge") == "reject"
    # a foreign tick or gap before the episode start (set-up) is allowed
    setup = [{"caller": "sr.py:scenario_runner", "frame": 1}] + [e for e in ok if e["frame"] > 2]
    assert sr.verdict(setup, start_frame=3, owner="bridge") == "keep"
