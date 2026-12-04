import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from hybrid_av.config import load_dataclass
from hybrid_av.policy.io import policy_hash
from hybrid_av.weightspace import validate
from hybrid_av.weightspace.schema import WeightSpaceConfig
from hybrid_av.weightspace.ws_remote import remote_eval_fn, remote_rollout_fn

ROOT = Path(__file__).resolve().parents[2]
CFG = replace(WeightSpaceConfig(), backend="carla", servers=(2000,), remote="carla-pod")
SUMMARY = {
    "ood_success_rate": 0.9,
    "ood_failure_reasons": {"x": 4},
    "nominal_scores": [1.0, 2.0],
    "nominal_collision_seeds": [3],
    "nominal_mpc_fallbacks": 1,
    "env_steps": 99,
}


def fake_run(stdout=None, rc=0, stderr=""):
    stdout = stdout or json.dumps(SUMMARY)
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)

    run.calls = calls
    return run


def test_ws_remote_eval_json_equals_in_process(tmp_path, zero_policy):
    from hybrid_av.policy.io import save_policy

    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({"gate_ood_seeds": [50010, 50011], "retention_seeds": [50000, 50001]}))
    pol = tmp_path / "p.pt"
    save_policy(zero_policy, pol, {})
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ws_remote.py"), "eval", "--config", str(cfg_path)]
        + ["--family", "wet_curve", "--policy", str(pol)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    got = json.loads(r.stdout.strip().splitlines()[-1])
    want = validate.make_eval_fn(
        "wet_curve", load_dataclass(WeightSpaceConfig, cfg_path), validate.default_stack_factory
    )(zero_policy)
    assert got["ood_success_rate"] == want.ood_success_rate
    assert got["ood_failure_reasons"] == want.ood_failure_reasons
    assert got["nominal_scores"] == list(want.nominal_scores)
    assert got["nominal_collision_seeds"] == sorted(want.nominal_collision_seeds)
    assert got["nominal_mpc_fallbacks"] == want.nominal_mpc_fallbacks
    assert got["env_steps"] == want.env_steps


def test_remote_sends_policy_once_per_hash(zero_policy):
    run = fake_run()
    f = remote_eval_fn("wet_curve", CFG, run)
    s = f(zero_policy)
    f(zero_policy)
    kinds = [c[0] for c in run.calls]
    assert kinds == ["scp", "ssh", "ssh"]
    assert policy_hash(zero_policy) in run.calls[0][-1]
    assert isinstance(s.nominal_scores, np.ndarray) and s.nominal_collision_seeds == frozenset({3})


def test_remote_command_shape(zero_policy):
    run = fake_run()
    remote_eval_fn("wet_curve", CFG, run)(zero_policy)
    ssh = run.calls[1]
    assert ssh[:2] == ["ssh", "carla-pod"]
    assert "cd /workspace/carla-sim" in ssh[2] and "python scripts/ws_remote.py eval" in ssh[2]
    assert "uv run" not in ssh[2] and "--family wet_curve" in ssh[2]
    assert run.calls[0][-1].startswith("carla-pod:/workspace/runs/ws_remote/")


def test_remote_failure_retries_once_then_raises(zero_policy):
    run = fake_run(rc=1, stderr="\n".join(f"line{i}" for i in range(30)))
    with pytest.raises(RuntimeError) as e:
        remote_eval_fn("wet_curve", CFG, run)(zero_policy)
    assert len(run.calls) == 2 and "line29" in str(e.value) and "line9" not in str(e.value)


def test_remote_requires_carla_backend(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("backend: litesim\nremote: carla-pod\n")
    with pytest.raises(ValueError, match="remote"):
        load_dataclass(WeightSpaceConfig, p)


def test_remote_eval_fn_passes_ood_only(zero_policy):
    run = fake_run(stdout=json.dumps({**SUMMARY, "nominal_scores": []}))
    f = remote_eval_fn("wet_curve", CFG, run)
    f(zero_policy, ood_only=True)
    assert "--ood-only" in run.calls[1][2]
    f(zero_policy)  # the OOD episodes are not run again: the cached result goes to the pod
    assert "--ood-only" not in run.calls[2][2] and "--ood-cache" in run.calls[2][2]


def test_remote_rollout(zero_policy):
    out = {"failed": False, "reason": "", "steps": 5}
    run = fake_run(stdout="motd\n" + json.dumps(out))
    assert remote_rollout_fn(CFG, run)(zero_policy, "nominal", 3) == out
    assert "--scenario nominal --seed 3" in run.calls[1][2]


def test_make_eval_fn_dispatches_on_remote(monkeypatch):
    monkeypatch.setattr("hybrid_av.weightspace.ws_remote.remote_eval_fn", lambda fam, cfg: ("remote", fam))
    assert validate.make_eval_fn("wet_curve", CFG, validate.default_stack_factory) == ("remote", "wet_curve")
    local = replace(CFG, remote="")
    assert callable(validate.make_eval_fn("wet_curve", local, validate.default_stack_factory))
