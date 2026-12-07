import dataclasses

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from tests.rl.helpers import _env


def test_check_env():
    check_env(_env(), skip_render_check=True)


def test_step_advances_two_sim_steps():
    e = _env()
    e.reset(seed=0)
    _, _, _, _, info = e.step(np.zeros(3, np.float32))
    t1 = info["step_info"].sim_time
    _, _, _, _, info = e.step(np.zeros(3, np.float32))
    assert abs(info["step_info"].sim_time - t1 - 0.10) < 1e-9


def test_reset_deterministic():
    a, _ = _env().reset(seed=3)
    b, _ = _env().reset(seed=3)
    np.testing.assert_array_equal(a, b)


calls = []


class CrashSim(LiteSim):  # reports a vehicle collision on every sim step
    def step(self, cmd):
        obs, info = super().step(cmd)
        calls.append(1)
        return obs, dataclasses.replace(info, collision="vehicle")


def test_termination_mid_period():
    e = _env(sim_cls=CrashSim)
    e.reset(seed=0)
    calls.clear()
    _, reward, terminated, truncated, _ = e.step(np.zeros(3, np.float32))
    assert terminated and not truncated and len(calls) == 1 and reward < 0


def test_timeout_is_truncation():  # time limit = 2 sim steps
    e = _env(edit=lambda sc: dataclasses.replace(sc, time_limit=0.1))
    e.reset(seed=0)
    _, _, terminated, truncated, info = e.step(np.zeros(3, np.float32))
    assert truncated and not terminated and info["step_info"].timeout


def test_scenario_mix_is_half_ood_half_nominal():
    from hybrid_av.rl.env import scenario_sampler

    rng = np.random.default_rng(0)
    s = scenario_sampler("wet_curve", "litesim")
    share = sum(s(rng).name == "wet_curve" for _ in range(2000)) / 2000
    assert 0.45 <= share <= 0.55


def test_sampler_seed_ranges():
    from hybrid_av.rl.env import scenario_sampler

    rng = np.random.default_rng(0)
    lite = [scenario_sampler("nominal", "litesim")(rng).seed for _ in range(1500)]
    assert max(lite) < 10000 and max(lite) >= 9900  # unchanged recipe: the whole 0-9,999 range
    seeds = []

    def spy(family, seed, overrides=None):
        seeds.append(seed)
        return make_scenario("nominal", seed)

    import hybrid_av.rl.env as env_mod

    mp = pytest.MonkeyPatch()
    mp.setattr(env_mod, "make_scenario", spy)
    mp.setattr(env_mod, "_carla_route", lambda sc, family, seed: sc)
    try:
        s = scenario_sampler("nominal", "carla")
        for _ in range(1500):
            s(rng)
    finally:
        mp.undo()
    assert max(seeds) < 9900  # 9,900-9,999 kept for evaluation


def test_litesim_default_sampler_stream_unchanged():
    from hybrid_av.rl.env import nominal_sampler, scenario_sampler

    a, b = np.random.default_rng(3), np.random.default_rng(3)
    assert [nominal_sampler(a).seed for _ in range(20)] == [
        scenario_sampler("nominal", "litesim")(b).seed for _ in range(20)
    ]


def test_env_close_closes_sim():
    env = _env()
    closed = []
    env.sim.close = lambda: closed.append(1)
    env.close()
    assert closed == [1]


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_ppo", "scripts/train_ppo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_closes_carla_session(fake_carla):
    from functools import partial

    from hybrid_av.rl.bc import collect_expert_dataset
    from hybrid_av.rl.expert import ExpertPolicy
    from hybrid_av.rl.reward import RewardConfig

    fn = partial(_script().make_env, RewardConfig(), "carla", 2000, "nominal")
    collect_expert_dataset([fn], ExpertPolicy(), 3, seed=0)
    w = fake_carla.last_world
    assert not w.settings.synchronous_mode and not [a for a in w.actors if not a.destroyed]


def test_carla_sampler_one_town_per_block_and_same_coverage():
    from hybrid_av.rl.env import scenario_sampler

    block = 25

    def run(worker, n):
        s = scenario_sampler("nominal", "carla", worker, block)
        rng = np.random.default_rng(worker)
        return [s(rng) for _ in range(n)]

    first = run(0, block)
    assert len({sc.carla_route["town"] for sc in first}) == 1
    seen = {(sc.carla_route["town"], sc.seed % 10) for sc in run(0, 4 * block * 20)}
    assert {t for t, _ in seen} == {"Town01", "Town02", "Town03_Opt", "Town05"}
    assert {j for _, j in seen} == set(range(10))  # every route of the old seed % 10 scheme is still drawn
    assert max(sc.seed for sc in run(0, 4 * block * 20)) < 9900
    assert [sc.seed for sc in run(1, 60)] == [sc.seed for sc in run(1, 60)]


def _loads_over_resets(fake_carla, monkeypatch, mix, n):
    from functools import partial

    import hybrid_av.sim.carla_backend.sim as sim_mod
    from hybrid_av.rl.reward import RewardConfig
    from tests.fakes.carla_fake.agents.navigation.local_planner import RoadOption

    real = sim_mod.trace_waypoints

    def trace(wmap, start, goal, *a, **k):  # the fake planner knows no roads: a straight route from the start
        fake_carla.planner_trace = [
            (fake_carla.Waypoint(fake_carla.Transform(fake_carla.Location(start[0] + i, start[1], 0)), 3.5),
             RoadOption.LANEFOLLOW)
            for i in range(300)
        ]  # fmt: skip
        return real(wmap, start, goal, *a, **k)

    monkeypatch.setattr(sim_mod, "trace_waypoints", trace)
    env = partial(_script().make_env, RewardConfig(), "carla", 2000, mix)()
    for _ in range(n):
        env.reset()
    env.close()
    return fake_carla.load_world_calls


def test_carla_env_loads_each_map_once_per_block(fake_carla, monkeypatch):
    assert _loads_over_resets(fake_carla, monkeypatch, "nominal", 6) <= 1


@pytest.mark.parametrize("mix", ["wet_curve", "merge_deadlock"])
def test_ood_mix_stays_in_its_town(fake_carla, monkeypatch, mix):
    assert _loads_over_resets(fake_carla, monkeypatch, mix, 50) <= 1


def test_carla_nominal_route_weights_are_one_tenth():
    from collections import Counter

    from hybrid_av.rl.env import scenario_sampler

    s, rng = scenario_sampler("nominal", "carla", 0, 25), np.random.default_rng(0)
    c = Counter(s(rng).seed % 10 for _ in range(20000))
    assert all(abs(c[j] / 20000 - 0.1) <= 0.01 for j in range(10))


def test_carla_sampler_start_block_comes_from_rng():
    from hybrid_av.rl.env import scenario_sampler

    def first(seed):
        return scenario_sampler("nominal", "carla", 0, 25)(np.random.default_rng(seed)).carla_route["town"]

    assert len({first(i) for i in range(40)}) > 1  # rounds do not all start at the same block
    assert first(3) == first(3)
