"""Run CARLA gates and rollouts on a remote host over ssh, for an editor that stays on the Mac (X1 A10).

The pod runs `scripts/ws_remote.py`, which calls the in-process CARLA path next to the servers.
Needs `/workspace/runs/ws_remote/` on the pod (created at bring-up) and a `ssh`/`scp` alias `cfg.remote`.
"""

import json
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hybrid_av.policy.io import policy_hash, save_policy
from hybrid_av.policy.network import CompactPolicy
from hybrid_av.weightspace.schema import WeightSpaceConfig
from hybrid_av.weightspace.validate import EvalSummary

POD_DIR = "/workspace/runs/ws_remote"
POD_REPO = "/workspace/carla-sim"
POD_CONFIG = "configs/weightspace/carla_remote.yaml"


def summary_to_json(s: EvalSummary) -> dict:
    return {
        "ood_success_rate": s.ood_success_rate,
        "ood_failure_reasons": dict(s.ood_failure_reasons),
        "nominal_scores": [float(x) for x in s.nominal_scores],
        "nominal_collision_seeds": sorted(s.nominal_collision_seeds),
        "nominal_mpc_fallbacks": s.nominal_mpc_fallbacks,
        "env_steps": s.env_steps,
    }


def _summary_from_json(d: dict) -> EvalSummary:
    return EvalSummary(
        d["ood_success_rate"],
        d["ood_failure_reasons"],
        np.array(d["nominal_scores"]),
        frozenset(d["nominal_collision_seeds"]),
        d["nominal_mpc_fallbacks"],
        d["env_steps"],
    )


def _call(run: Callable, cmd: list[str]) -> str:
    """stdout of `cmd`; one retry, then RuntimeError with the stderr tail (no silent partial gate)."""
    for attempt in range(2):
        r = run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
    tail = "\n".join((r.stderr or "").splitlines()[-20:])
    raise RuntimeError(f"remote command failed twice ({cmd[0]} {cmd[1]}):\n{tail}")


def _json_line(out: str) -> dict:
    return json.loads([ln for ln in out.splitlines() if ln.strip()][-1])  # a login shell may print a banner


class _Pod:
    def __init__(self, cfg: WeightSpaceConfig, run: Callable):
        self.cfg, self.run, self.sent = cfg, run, set()
        # servers are only known at run time, so the Mac config goes over as overrides on top of POD_CONFIG
        self.override = json.dumps({k: v for k, v in asdict(cfg).items() if k != "remote"})

    def call(self, verb: str, policy: CompactPolicy, args: str, pod_args: str = "") -> dict:
        h = policy_hash(policy)
        pod_policy = f"{POD_DIR}/{h}.pt"
        if h not in self.sent:
            with tempfile.TemporaryDirectory() as d:
                save_policy(policy, Path(d) / f"{h}.pt", {})
                _call(self.run, ["scp", str(Path(d) / f"{h}.pt"), f"{self.cfg.remote}:{pod_policy}"])
            self.sent.add(h)
        inner = (
            f"cd {POD_REPO} && python scripts/ws_remote.py {verb} --config {POD_CONFIG} "
            f"--override {shlex.quote(self.override)} --policy {pod_policy} {args}"
        )
        return _json_line(_call(self.run, ["ssh", self.cfg.remote, f"bash -lc {shlex.quote(inner)}"]))


def remote_eval_fn(
    family: str, cfg: WeightSpaceConfig, run: Callable = subprocess.run
) -> Callable[..., EvalSummary]:
    pod, ood = _Pod(cfg, run), {}  # ood: hash -> OOD result of an ood_only call, handed to the pod later

    def eval_fn(policy: CompactPolicy, ood_only: bool = False) -> EvalSummary:
        h, args = policy_hash(policy), f"--family {family}"
        if ood_only:
            args += " --ood-only"
        elif h in ood:
            args += f" --ood-cache {shlex.quote(json.dumps(ood[h]))}"
        d = pod.call("eval", policy, args)
        if ood_only:
            ood[h] = [d["ood_success_rate"], d["ood_failure_reasons"], d["env_steps"]]
        return _summary_from_json(d)

    return eval_fn


def remote_rollout_fn(
    cfg: WeightSpaceConfig, run: Callable = subprocess.run
) -> Callable[[CompactPolicy, str, int], dict]:
    pod = _Pod(cfg, run)
    return lambda policy, scenario, seed: pod.call("rollout", policy, f"--scenario {scenario} --seed {seed}")
