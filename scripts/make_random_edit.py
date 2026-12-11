"""Random-edit control for the wet-curve edit: same number of changed weights and the same |delta| values as the real
edit, put on random positions of the base policy with random signs. Usage: make_random_edit.py [--seed 0]"""

import argparse
from pathlib import Path

import numpy as np
import torch

from hybrid_av.policy.io import load_policy, save_policy

D = Path("results/litesim/heldout/policies")


def make(base_path, edited_path, out, seed=0) -> int:
    base, meta = load_policy(Path(base_path))
    sd = {k: v.clone() for k, v in base.state_dict().items()}
    edited = load_policy(Path(edited_path))[0].state_dict()
    mags = torch.cat([(edited[k] - sd[k]).flatten() for k in sd])
    mags = mags[mags != 0].abs().numpy()
    rng = np.random.default_rng(seed)
    sizes = [v.numel() for v in sd.values()]
    pos = rng.choice(sum(sizes), size=len(mags), replace=False)
    delta = torch.from_numpy(rng.permutation(mags) * rng.choice([-1.0, 1.0], len(mags))).float()
    flat = torch.zeros(sum(sizes))
    flat[pos] = delta
    for (k, v), part in zip(sd.items(), flat.split(sizes)):
        v += part.view_as(v)
    base.load_state_dict(sd)
    save_policy(base, Path(out), {**meta, "random_edit_of": str(edited_path), "seed": seed})
    return len(mags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(
        "changed weights:", make(D / "base_policy.pt", D / "edited_wet.pt", D / "random_edit_wet.pt", a.seed)
    )
