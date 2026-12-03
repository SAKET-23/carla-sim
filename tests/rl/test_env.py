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
