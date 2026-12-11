import importlib.util

import torch

from hybrid_av.policy.io import load_policy

_spec = importlib.util.spec_from_file_location("make_random_edit", "scripts/make_random_edit.py")
mre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mre)

BASE, EDITED = (
    "results/litesim/heldout/policies/base_policy.pt",
    "results/litesim/heldout/policies/edited_wet.pt",
)


def _changed(a, b):
    return sum(int((a[k] != b[k]).sum()) for k in a)


def test_random_edit_matches_real_edit_sparsity_and_magnitudes(tmp_path):
    out = tmp_path / "r.pt"
    mre.make(BASE, EDITED, out, seed=0)
    base, edited, rnd = (load_policy(p)[0].state_dict() for p in (BASE, EDITED, out))
    assert _changed(base, rnd) == _changed(base, edited) > 0
    d_real = torch.cat([(edited[k] - base[k]).flatten() for k in base])
    d_rand = torch.cat([(rnd[k] - base[k]).flatten() for k in base])
    assert torch.allclose(
        d_real[d_real != 0].abs().sort().values, d_rand[d_rand != 0].abs().sort().values, atol=1e-6
    )
    assert _changed(edited, rnd) > 0  # not the same positions


def test_random_edit_deterministic(tmp_path):
    mre.make(BASE, EDITED, tmp_path / "a.pt", seed=0)
    mre.make(BASE, EDITED, tmp_path / "b.pt", seed=0)
    a, b = (load_policy(tmp_path / n)[0].state_dict() for n in ("a.pt", "b.pt"))
    assert all(torch.equal(a[k], b[k]) for k in a)
