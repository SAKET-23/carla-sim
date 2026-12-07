"""Train the CompactPolicy: optional behaviour-cloning warm start from the expert, then vectorised PPO in LiteSim."""

import argparse
import dataclasses
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from hybrid_av.config import load_dataclass, make_run_dir, seed_everything
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.policy.io import load_policy, save_policy
from hybrid_av.rl.bc import behaviour_clone, collect_expert_dataset, dagger
from hybrid_av.rl.env import DrivingEnv, scenario_sampler
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.rl.ppo import PPOConfig, train_ppo
from hybrid_av.rl.reward import RewardConfig
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def _litesim() -> LiteSim:
    return LiteSim(VehicleParams(), LongitudinalMap())


def make_env(
    reward: RewardConfig,
    backend: str = "litesim",
    port: int | None = None,
    mix: str = "nominal",
    worker: int = 0,
) -> DrivingEnv:
    """Training env (training seeds only); picklable via functools.partial for AsyncVectorEnv."""
    if backend == "litesim":
        stack = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())
        return DrivingEnv(_litesim, scenario_sampler(mix, backend), stack, reward)
    from hybrid_av.eval.benchmark import _carla_setup
    from hybrid_av.sim.carla_backend.client import CarlaSimConfig
    from hybrid_av.sim.carla_backend.sim import CarlaSim

    params, lm, ref, scale = _carla_setup()
    cfg = CarlaSimConfig(
        port=port, tm_port=port + 6000, sensors=None, no_rendering=True, tire_friction_scale=scale
    )
    stack = AutonomyStack(params, lm, MPCConfig(), ref)
    return DrivingEnv(lambda: CarlaSim(cfg), scenario_sampler(mix, backend, worker), stack, reward)


def _save_round(d: Path, i: int, z, y, pol) -> None:
    """Temp files then rename, .pt last: the .pt is the commit marker `_last_round` keys on."""
    r = d / "rounds"
    r.mkdir(exist_ok=True)
    with open(r / f"tmp_{i:02d}.npz", "wb") as f:
        np.savez(f, z=z, y=y, val_loss=pol.val_loss)
    save_policy(pol, r / f"tmp_{i:02d}.pt", {"round": i})
    (r / f"tmp_{i:02d}.npz").replace(r / f"round_{i:02d}.npz")
    (r / f"tmp_{i:02d}.pt").replace(r / f"round_{i:02d}.pt")


def _last_round(d: Path) -> int:
    return max((int(p.stem[-2:]) for p in (d / "rounds").glob("round_*.pt")), default=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--reward-config", type=Path, default=Path("configs/reward/default.yaml"))
    ap.add_argument("--bc-steps", type=int, default=300_000)
    ap.add_argument("--dagger-rounds", type=int, default=0)
    ap.add_argument(
        "--dagger-steps", type=int, default=100_000, help="expert-labelled steps per DAgger round"
    )
    ap.add_argument(
        "--launch-weight", type=float, default=1.0, help="BC/DAgger loss weight of junction-launch samples"
    )
    ap.add_argument("--envs", type=int, default=None, help="parallel envs (default: n_envs from the config)")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--init-actor", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--backend", choices=["litesim", "carla"], default="litesim")
    ap.add_argument("--carla-ports", default="2000", help="comma-separated CARLA ports, one env each")
    ap.add_argument("--scenario-mix", choices=["nominal", "wet_curve", "merge_deadlock"], default="nominal")
    ap.add_argument(
        "--resume", type=Path, default=None, help="run dir with rounds/: continue its DAgger rounds"
    )
    a = ap.parse_args()

    overrides = {"total_steps": a.total_steps} if a.total_steps is not None else None
    cfg = load_dataclass(PPOConfig, a.config, overrides)
    reward = load_dataclass(RewardConfig, a.reward_config)
    ports = (
        [int(p) for p in a.carla_ports.split(",")]
        if a.backend == "carla"
        else [None] * (a.envs or cfg.n_envs)
    )
    n_envs = len(ports)
    seed_everything(cfg.seed)
    d = a.resume or make_run_dir(
        "train_ppo", {"ppo": cfg, "reward": reward, "args": vars(a) | {"envs": n_envs}}, root=a.out
    )
    env_fns = [partial(make_env, reward, a.backend, p, a.scenario_mix, k) for k, p in enumerate(ports)]

    init, bc_wall, dagger_wall, dagger_stats = None, 0.0, 0.0, []
    if a.resume is not None:
        i = _last_round(d)
        if i < 0:
            raise SystemExit(f"--resume: no rounds in {d}/rounds")
        t0 = time.time()
        pol0 = load_policy(d / "rounds" / f"round_{i:02d}.pt")[0]
        with np.load(d / "rounds" / f"round_{i:02d}.npz") as f:
            z, y = f["z"], f["y"]
        done = [
            {"round": k, "n_samples": len(np.load(d / "rounds" / f"round_{k:02d}.npz")["z"]),
             "val_loss": float(np.load(d / "rounds" / f"round_{k:02d}.npz")["val_loss"])}
            for k in range(1, i + 1)
        ]  # fmt: skip
        init, new = dagger(
            env_fns, ExpertPolicy(), z, y, a.dagger_rounds, a.dagger_steps, cfg.seed,
            launch_weight=a.launch_weight, on_round=partial(_save_round, d), start_round=i + 1, pol0=pol0,
        )  # fmt: skip
        dagger_stats, dagger_wall = done + new, time.time() - t0
    elif a.init_actor is not None:
        init = load_policy(a.init_actor)[0]
    elif a.bc_steps > 0:
        t0 = time.time()
        z, y = collect_expert_dataset(env_fns, ExpertPolicy(), a.bc_steps, cfg.seed)
        init = behaviour_clone(z, y, seed=cfg.seed, launch_weight=a.launch_weight)
        bc_wall = time.time() - t0
        print(f"BC: {len(z)} samples in {bc_wall:.1f}s")
        if a.dagger_rounds > 0:
            _save_round(d, 0, z, y, init)  # a crash in round 1 must not lose the BC collection
            t0 = time.time()
            init, dagger_stats = dagger(
                env_fns,
                ExpertPolicy(),
                z,
                y,
                a.dagger_rounds,
                a.dagger_steps,
                cfg.seed,
                launch_weight=a.launch_weight,
                on_round=partial(_save_round, d),
            )
            dagger_wall = time.time() - t0
            print(f"DAgger: {a.dagger_rounds} rounds in {dagger_wall:.1f}s, {dagger_stats[-1]}")
    t0 = time.time()
    train_ppo(env_fns, cfg, d, init_actor=init)
    ppo_wall = time.time() - t0
    print(f"PPO: {cfg.total_steps} steps in {ppo_wall:.1f}s")

    rows = (d / "train_log.csv").read_text().splitlines()
    final = dict(zip(rows[0].split(","), map(float, rows[-1].split(",")))) if len(rows) > 1 else {}
    metrics = {
        "bc_wall_s": bc_wall,
        "dagger_wall_s": dagger_wall,
        "dagger": dagger_stats,
        "ppo_wall_s": ppo_wall,
        "total_steps": int(final.get("step", cfg.total_steps)),
        "final_log_row": final,
        "ppo": dataclasses.asdict(cfg),
    }
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"run dir {d}")


if __name__ == "__main__":
    main()
