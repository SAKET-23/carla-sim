"""D1 diagnosis: per-term reward breakdown of policy checkpoints in the training env (training seeds, deterministic actions).

Also reports the mean |tanh action difference| to the base policy on the visited states (drift without an anchor).
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

import hybrid_av.rl.env as rl_env
from hybrid_av.policy.io import load_policy
from hybrid_av.rl.reward import RewardConfig, compute_reward
from hybrid_av.scenarios import make_scenario


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policies", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--base", type=Path, default=Path("results/litesim/phase3/actor_final.pt"))
    ap.add_argument("--family", default="wet_curve")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from train_ppo import make_env  # scripts/ is on sys.path when run as a script

    totals: dict[str, float] = collections.defaultdict(float)

    def tapped(*args):
        r, terms = compute_reward(*args)
        for k, v in terms.items():
            totals[k] += v
        return r, terms

    rl_env.compute_reward = tapped
    base = load_policy(a.base)[0]
    res = {}
    for spec in a.policies:
        name, p = spec.split("=")
        pol = load_policy(Path(p))[0]
        env = make_env(RewardConfig())
        env.sampler = lambda rng: make_scenario(a.family, int(rng.integers(0, 10000)))
        totals.clear()
        ends, diffs, steps = collections.Counter(), [], 0
        for ep in range(a.episodes):
            z, _ = env.reset(seed=1000 + ep)
            done = False
            while not done:
                with torch.no_grad():
                    zt = torch.as_tensor(z, dtype=torch.float32)
                    act = torch.tanh(pol.forward_with_activations(zt)[1]["out_pre"])
                    diffs.append(
                        float(
                            (act - torch.tanh(base.forward_with_activations(zt)[1]["out_pre"])).abs().mean()
                        )
                    )
                z, _, term, trunc, info = env.step(act.numpy())
                steps += 1
                done = term or trunc
            si = info["step_info"]
            ends["collision" if si.collision != "none" else "offroad" if si.off_road or si.route_deviation
                 else "complete" if si.route_completed else "blocked" if si.blocked else "timeout"] += 1  # fmt: skip
        env.close()
        res[name] = {
            "per_episode_terms": {k: round(v / a.episodes, 2) for k, v in totals.items()},
            "return_per_episode": round(sum(totals.values()) / a.episodes, 2),
            "steps_per_episode": steps / a.episodes,
            "ends": dict(ends),
            "mean_abs_action_diff_to_base": float(np.mean(diffs)),
        }
        print(name, json.dumps(res[name]))
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
