"""F4: a LiteSim steering lag the controller does not model raises steering jerk; modelling the same lag removes it."""

import dataclasses

import numpy as np
import pytest

from hybrid_av.eval.metrics import steady_state_metrics
from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import TyreParams, VehicleParams

TAU = 0.15


def _run(controller: str, plant_tau: float, model_tau: float) -> dict:
    p, lm, nm = VehicleParams(), LongitudinalMap(), None
    sc = make_scenario("nominal", 50003)
    if controller == "nmpc":  # IPOPT is slow: the first 25 s are enough to see the effect
        sc = dataclasses.replace(sc, time_limit=25.0)
    if controller == "nmpc":
        pytest.importorskip("casadi")
        nm = NMPCConfig(steer_tau=model_tau)
    mpc = MPCConfig(N=nm.N, dt=nm.dt, steer_tau=model_tau) if nm else MPCConfig(steer_tau=model_tau)
    stack = AutonomyStack(p, lm, mpc, ReferenceConfig())
    if nm:  # acados is not available everywhere: IPOPT
        stack.mpc = BicycleNMPC(p, TyreParams(), nm, backend="ipopt")
    sim = LiteSim(p, lm, steer_tau=plant_tau)
    res = run_episode(sim, sc, stack, ConstantAction())
    m = steady_state_metrics(res.trace, sc, sim.dt)
    return {k: m[k] for k in ("steering_jerk_rms_ss", "cross_track_rmse_ss", "heading_rmse_deg_ss")}


@pytest.mark.parametrize("controller", ["ltv", "nmpc"])
def test_matched_lag_model_restores_jerk(controller):
    base, lagged, matched = _run(controller, 0, 0), _run(controller, TAU, 0), _run(controller, TAU, TAU)
    assert lagged["steering_jerk_rms_ss"] > 1.5 * base["steering_jerk_rms_ss"]  # the lag hurts unmodelled
    assert matched["steering_jerk_rms_ss"] <= 1.5 * base["steering_jerk_rms_ss"]
    for k in ("cross_track_rmse_ss", "heading_rmse_deg_ss"):
        assert matched[k] <= 1.1 * base[k] + 1e-3
