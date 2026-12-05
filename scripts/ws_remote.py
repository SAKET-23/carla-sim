"""Pod side of ws_remote: one gate evaluation or rollout, one JSON object on stdout."""

import argparse
import json
from dataclasses import replace

from hybrid_av.config import load_dataclass
from hybrid_av.policy.io import load_policy, policy_hash
from hybrid_av.weightspace.editors.anthropic_editor import _default_rollout_fn
from hybrid_av.weightspace.schema import WeightSpaceConfig
from hybrid_av.weightspace.validate import default_stack_factory, make_eval_fn
from hybrid_av.weightspace.ws_remote import summary_to_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("verb", choices=["eval", "rollout"])
    p.add_argument("--config", required=True)
    p.add_argument("--override", default="{}", help="JSON dict of WeightSpaceConfig fields")
    p.add_argument("--policy", required=True)
    p.add_argument("--family")
    p.add_argument("--ood-only", action="store_true")
    p.add_argument("--ood-cache", help="JSON [rate, reasons, env_steps] of an earlier --ood-only call")
    p.add_argument("--scenario")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    cfg = replace(load_dataclass(WeightSpaceConfig, a.config, json.loads(a.override)), remote="")
    policy, _ = load_policy(a.policy)
    if a.verb == "eval":
        fn = make_eval_fn(a.family, cfg, default_stack_factory)
        if a.ood_cache:
            r, reasons, steps = json.loads(a.ood_cache)
            fn.ood_cache[policy_hash(policy)] = (r, reasons, steps)
        print(json.dumps(summary_to_json(fn(policy, ood_only=a.ood_only))))
    else:
        print(json.dumps(_default_rollout_fn(cfg)(policy, a.scenario, a.seed)))


if __name__ == "__main__":  # spawned gate workers re-import this file
    main()
