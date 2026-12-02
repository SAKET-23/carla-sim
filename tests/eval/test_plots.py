import numpy as np

from hybrid_av.eval import plots
from hybrid_av.policy.io import load_policy
from tests.eval.synth import make_bench


def test_all_ten_plots_render_from_synthetic_rows(tmp_path):
    make_bench(tmp_path / "b")
    out = plots.render_all(tmp_path / "b", tmp_path / "p")
    assert len(out) == 10 and all(p.stat().st_size > 0 for p in out)
    assert load_policy(tmp_path / "b/policies/M0.pt")  # the layout the plots read


def test_commit_gap_ignores_standstill_start():
    from hybrid_av.eval.plots import _I_GAP, _commit_gap
    from hybrid_av.features.spec import denormalize

    v = np.concatenate([np.zeros(10), np.full(20, 5.0), np.full(10, 0.5), np.full(10, 4.0)])
    z = np.zeros((len(v), 24), np.float32)
    z[:, _I_GAP] = np.linspace(-1, 1, len(v))
    assert _commit_gap({"vx": v, "z": z}) == float(denormalize(z)[40, _I_GAP])
