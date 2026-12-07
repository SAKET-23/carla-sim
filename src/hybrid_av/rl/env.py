"""Gymnasium environment over the autonomy stack (Plan/02-system-design/interfaces.md section 10)."""

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from hybrid_av.features.extractor import FeatureFrame
from hybrid_av.policy.network import scale_action
from hybrid_av.rl.reward import RewardConfig, compute_reward
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import Scenario, Sim
from hybrid_av.stack import AutonomyStack


class _InfoFrame(FeatureFrame):
    """FeatureFrame with array-safe equality, so gymnasium's determinism checks can compare info dicts."""

    def __eq__(self, other):
        return np.array_equal(self.raw, other.raw) and self.route_s == other.route_s


_ROUTES = Path(__file__).resolve().parents[3] / "configs/scenarios/carla_routes.yaml"


def nominal_sampler(rng: np.random.Generator) -> Scenario:
    return make_scenario("nominal", int(rng.integers(0, 10000)))


def _carla_route(sc: Scenario, family: str, seed: int) -> Scenario:
    from hybrid_av.sim.carla_backend.routes import carla_scenario

    return carla_scenario(sc, family, seed, None, _ROUTES, True)


def _nominal_towns(only_town: str | None = None) -> list[list[int]]:
    """Route indices (seed % 10) of the nominal CARLA routes, grouped by town in first-appearance order."""
    table = yaml.safe_load((_ROUTES).read_text())["nominal"]
    towns: dict[str, list[int]] = {}
    for j, r in enumerate(table):
        if only_town in (None, r["town"]):
            towns.setdefault(r["town"], []).append(j)
    return list(towns.values())


def scenario_sampler(
    mix: str, backend: str, worker: int = 0, block: int = 25
) -> Callable[[np.random.Generator], Scenario]:
    """Training scenarios: `mix` family 50 % and nominal 50 % (all nominal for mix="nominal").

    Seeds are training seeds only: 0-9,999 on LiteSim, 0-9,899 on CARLA (9,900-9,999 are kept for evaluation).
    On CARLA the route is seed % 10, so the sampler stays in one town for `block` episodes (a map load takes
    minutes) and starts at an rng-drawn block offset by `worker`, so envs and DAgger rounds begin in different towns; over a run it still draws
    every seed of the range uniformly within each town.
    """
    if backend != "carla":

        def sample(rng: np.random.Generator) -> Scenario:
            seed = int(rng.integers(0, 10000))
            family = mix if mix != "nominal" and rng.random() < 0.5 else "nominal"
            return make_scenario(family, seed)

        return sample

    # An OOD family has one route in one town: keep the nominal half in that town, or every episode reloads maps.
    town = None if mix == "nominal" else yaml.safe_load(_ROUTES.read_text())[mix]["town"]
    groups = [g for g in _nominal_towns(town) for _ in g]  # one block per route: each route keeps weight 1/10
    n = []  # n[0] is the episode count; the first call draws the starting block from rng

    def sample(rng: np.random.Generator) -> Scenario:
        if not n:
            n.append(int(rng.integers(0, len(groups))) * block)
        routes = groups[(worker + n[0] // block) % len(groups)]
        n[0] += 1
        seed = 10 * int(rng.integers(0, 990)) + routes[int(rng.integers(0, len(routes)))]
        family = mix if mix != "nominal" and rng.random() < 0.5 else "nominal"
        return _carla_route(make_scenario(family, seed), family, seed)

    return sample


class DrivingEnv(gym.Env):
    def __init__(
        self,
        sim_factory: Callable[[], Sim],
        scenario_sampler: Callable[[np.random.Generator], Scenario],
        stack: AutonomyStack,
        reward_cfg: RewardConfig,
        policy_period: int = 2,
    ) -> None:
        self.sim, self.sampler, self.stack = sim_factory(), scenario_sampler, stack
        self.cfg, self.period = reward_cfg, policy_period
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (24,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def close(self):
        self.sim.close()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._obs = self.sim.reset(self.sampler(self.np_random))
        self.route = self.sim.route()
        self.stack.reset(self.route)
        self._frame = self.stack.features(self._obs)
        self._prev = scale_action(np.zeros(3))
        return self._frame.z, {}

    def step(self, action):
        a = scale_action(np.clip(action, -1.0, 1.0))
        total = 0.0
        for k in range(self.period):
            out = self.stack.act(self._obs, a, self._frame)
            self._obs, info = self.sim.step(out.command)
            cur = self.stack.features(self._obs)
            r, _ = compute_reward(self._frame, cur, info, out.mpc, a, self._prev if k == 0 else a, self.cfg)
            total, self._frame = total + r, cur
            terminated = (
                info.collision != "none"
                or info.off_road
                or info.route_completed
                or info.route_deviation
                or info.blocked
            )
            if terminated or info.timeout:
                break
        self._prev = a
        info_out = {
            "step_info": info,
            "progress": min(1.0, info.route_s / self.route.length),
            "mpc_status": out.mpc.status,
            "frame": _InfoFrame(**vars(self._frame)),
        }
        return self._frame.z, total, terminated, info.timeout and not terminated, info_out
