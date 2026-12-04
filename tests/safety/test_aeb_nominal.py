from dataclasses import replace

import numpy as np
import pytest

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.safety.aeb import AebConfig, AebState, aeb, objects_from_ground_truth
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def aeb_triggers(seed: int, sigma: float = 0.3) -> tuple[int, str]:
    """Monitor only: AEB on noisy ground-truth objects along a nominal LiteSim route driven by the stack."""
    p, lm, cfg = VehicleParams(), LongitudinalMap(), AebConfig()
    sim, st, src = LiteSim(p, lm), AutonomyStack(p, lm, MPCConfig(), ReferenceConfig()), ExpertPolicy()
    rng = np.random.default_rng(seed)
    obs = sim.reset(make_scenario("nominal", seed))
    st.reset(sim.route())
    state, triggers, was, action = AebState(), 0, False, None
    for k in range(4000):
        f = st.features(obs)
        if k % 2 == 0:
            action = src(f.z, f)
        out = st.act(obs, action, f)
        noisy = [replace(o, x=o.x + rng.normal(0, sigma), y=o.y + rng.normal(0, sigma)) for o in obs.objects]
        objs = objects_from_ground_truth(obs.ego, noisy, cfg)
        eng, _, state = aeb(objs, obs.ego.vx, f.mu_est, state, cfg, out.control.delta)
        triggers, was = triggers + (eng and not was), eng
        obs, info = sim.step(out.command)
        if info.route_completed or info.collision != "none" or info.timeout or info.blocked:
            return triggers, info.collision
    return triggers, "maxticks"


@pytest.mark.slow
def test_aeb_no_false_trigger_on_nominal_litesim_routes():
    """F3-07: 50 nominal routes (seeds 0-49), sigma 0.3 m position noise: 0 triggers."""
    res = {s: aeb_triggers(s) for s in range(50)}
    assert {s: r for s, r in res.items() if r[0]} == {}, res
