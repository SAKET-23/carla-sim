import json
import subprocess
import sys


def test_train_cli_tiny(tmp_path):
    subprocess.run([sys.executable, "scripts/train_ppo.py", "--config", "configs/ppo/litesim_nominal.yaml",
                    "--bc-steps", "200", "--envs", "1", "--total-steps", "512", "--out", str(tmp_path)], check=True)  # fmt: skip
    run = next(tmp_path.iterdir())
    m = json.loads((run / "metrics.json").read_text())
    assert (run / "actor_final.pt").exists() and m["total_steps"] >= 512 and m["ppo_wall_s"] > 0


def test_train_cli_dagger_tiny(tmp_path):
    subprocess.run([sys.executable, "scripts/train_ppo.py", "--config", "configs/ppo/litesim_nominal.yaml",
                    "--bc-steps", "200", "--dagger-rounds", "1", "--dagger-steps", "200", "--envs", "1",
                    "--total-steps", "0", "--out", str(tmp_path)], check=True)  # fmt: skip
    run = next(tmp_path.iterdir())
    m = json.loads((run / "metrics.json").read_text())
    assert (run / "actor_final.pt").exists() and m["dagger_wall_s"] > 0 and len(m["dagger"]) == 1


def _train(tmp_path, *extra):
    subprocess.run([sys.executable, "scripts/train_ppo.py", "--config", "configs/ppo/litesim_nominal.yaml",
                    "--bc-steps", "200", "--dagger-steps", "200", "--envs", "1", "--total-steps", "0",
                    "--out", str(tmp_path), *extra], check=True)  # fmt: skip


def test_resume_does_not_duplicate_round_checkpoints(tmp_path):
    _train(tmp_path, "--dagger-rounds", "2")
    run = next(tmp_path.iterdir())
    _train(tmp_path, "--dagger-rounds", "4", "--resume", str(run))
    assert sorted(p.name for p in (run / "rounds").iterdir()) == [
        f"round_0{i}.{e}" for i in (1, 2, 3, 4) for e in ("npz", "pt")
    ]
    assert len(list(tmp_path.iterdir())) == 1
    m = json.loads((run / "metrics.json").read_text())
    assert [s["round"] for s in m["dagger"]] == [1, 2, 3, 4]
    assert m["dagger"][-1]["n_samples"] == 1000


def test_litesim_default_path_unchanged(tmp_path):
    _train(tmp_path, "--dagger-rounds", "1")  # no --backend: LiteSim, BC dataset of exactly bc-steps samples
    m = json.loads((next(tmp_path.iterdir()) / "metrics.json").read_text())
    assert m["dagger"][0]["n_samples"] == 400


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_ppo", "scripts/train_ppo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_carla_backend_builds_one_env_per_port(fake_carla):
    from functools import partial

    from hybrid_av.rl.reward import RewardConfig

    mod = _script()
    envs = [partial(mod.make_env, RewardConfig(), "carla", p, "nominal")() for p in (2000, 3000)]
    assert [(e.sim.cfg.port, e.sim.cfg.tm_port) for e in envs] == [(2000, 8000), (3000, 9000)]
    assert all(e.sim.cfg.no_rendering for e in envs)


def test_finetune_ood_yaml_loads_into_ppoconfig():
    from hybrid_av.config import load_dataclass
    from hybrid_av.rl.ppo import PPOConfig

    ft = load_dataclass(PPOConfig, "configs/ppo/finetune_ood.yaml")
    base = load_dataclass(PPOConfig, "configs/ppo/litesim_nominal.yaml")
    assert ft == base
    dg = load_dataclass(PPOConfig, "configs/ppo/carla_dagger.yaml")
    assert dg.n_envs >= 1
