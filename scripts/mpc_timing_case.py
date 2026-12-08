"""One MPC timing case for infra/runpod/x0/mpc_timing.sh; prints `n,p50_ms,p99_ms,max_ms` (first 50 ticks dropped).
`bare`: BicycleMPC.solve in the bench_mpc closed loop. `nmpc`: the acados RTI BicycleNMPC.solve in the same loop (configs/mpc/nmpc.yaml). `node`: the mpc_node path (MpcCore.features + act = AutonomyStack),
same MPCConfig (N=20), same 10 m/s start and 2000-step default."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "ros2_ws/src/hybrid_av_nodes")]

from bench_mpc import run_closed_loop
from hybrid_av_nodes.mpc_core import MpcCore

from hybrid_av.config import load_dataclass
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import EgoState, Observation, PolicyAction, TrafficContext, TrafficLightState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.dynamics import rk4_step
from hybrid_av.vehicle.params import TyreParams, VehicleParams

DISCARD, DT = 50, 0.05


def node_times(steps: int) -> np.ndarray:
    """Per-tick seconds of the node's compute (features + act) in a straight-road RK4 loop with a one-step delay."""
    params = VehicleParams()
    core = MpcCore(AutonomyStack(params, LongitudinalMap(), MPCConfig(), ReferenceConfig()))
    core.on_route(RouteBuilder.straight(10.0 * DT * steps + 200.0, 13.89))
    ctx = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 13.89, 3.5, 0.0, 0.1)
    x, u, times, action = np.array([10.0, 0, 0, 0, 0, 0]), np.zeros(2), [], PolicyAction(1.0, 0.0, 0.0)
    for k in range(steps):
        ego = EgoState(k * DT, x[3], x[4], x[5], x[0], x[1], x[2])
        obs = Observation(ego, (), ctx, float("nan"), "ground_truth")
        t0 = perf_counter()
        out = core.act(obs, action, core.features(obs))
        times.append(perf_counter() - t0)
        x = rk4_step(x, u, params, DT)
        u = np.array([out.control.delta, out.control.ax])
    return np.array(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["bare", "nmpc", "node"])
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    if a.mode == "nmpc":
        cfg = load_dataclass(NMPCConfig, ROOT / "configs/mpc/nmpc.yaml")
        t = run_closed_loop(BicycleNMPC(VehicleParams(), TyreParams(), cfg), "straight", a.steps, cfg.N)[0]
    elif a.mode == "bare":
        t = run_closed_loop(BicycleMPC(VehicleParams(), MPCConfig()), "straight", a.steps)[0]
    else:
        t = node_times(a.steps)
    ms = t[DISCARD:] * 1e3
    print(f"{len(ms)},{np.percentile(ms, 50):.3f},{np.percentile(ms, 99):.3f},{ms.max():.3f}")


if __name__ == "__main__":
    main()
