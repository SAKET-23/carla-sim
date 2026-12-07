from pathlib import Path

import numpy as np
import yaml

from hybrid_av.sim.carla_backend.traffic import keep_label, plan_walker_respawn
from hybrid_av.sim.carla_backend.weather import weather_schedule

CFG = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / "configs/perception/dataset_regen.yaml").read_text()
)


def test_weather_schedule_shares():
    sched = weather_schedule(100, 0, CFG["weather"])
    night = [w["sun_altitude_angle"] for w in sched if w["sun_altitude_angle"] < 0]
    day = [w["sun_altitude_angle"] for w in sched if w["sun_altitude_angle"] >= 0]
    assert len(night) == 20 and all(-30 <= s <= -10 for s in night)
    assert len(day) == 80 and all(15 <= s <= 90 for s in day)
    assert sum(w["precipitation"] >= 40 for w in sched) == 25
    assert sum(w["fog_density"] >= 20 for w in sched) == 10
    assert sched[0]["sun_altitude_angle"] < 0  # night at episode 0 (the B2 dry run looks for it)
    assert sched == weather_schedule(100, 0, CFG["weather"])
    assert sched != weather_schedule(100, 1, CFG["weather"])


def _dist(ego, p):
    return np.hypot(*(np.asarray(p) - ego))


def test_walker_respawn_stays_in_ring():
    ego = np.array([5.0, -3.0])
    walkers = np.array([[5.0 + 100, -3.0], [5.0 + 20, -3.0], [5.0 - 90, 40.0], [5.0, -3.0 + 59.0]])
    rng = np.random.default_rng(0)
    cand = np.random.default_rng(1).uniform(-120, 120, (400, 2)) + ego
    moves, short = plan_walker_respawn(ego, walkers, cand, (8, 45), rng)
    assert sorted(w for w, _ in moves) == [0, 2] and short == 0  # 20 m and 59 m walkers stay
    assert len({c for _, c in moves}) == 2
    for _, c in moves:
        assert 8 <= _dist(ego, cand[c]) <= 45
    again, _ = plan_walker_respawn(ego, walkers, cand, (8, 45), np.random.default_rng(0))
    assert again == moves


def test_walker_respawn_counts_shortfall():
    ego = np.zeros(2)
    walkers = np.array([[100.0, 0.0], [0.0, 120.0], [10.0, 0.0]])
    cand = np.array([[200.0, 0.0], [3.0, 0.0]])  # none inside 8-45 m
    moves, short = plan_walker_respawn(ego, walkers, cand, (8, 45), np.random.default_rng(0))
    assert moves == [] and short == 2


def test_keep_label_rule():
    assert keep_label(10, None) and not keep_label(9, None)
    assert keep_label(3, 0.06) and not keep_label(3, 0.04)
