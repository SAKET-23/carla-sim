from hybrid_av.eval import plots
from hybrid_av.policy.io import load_policy
from tests.eval.synth import make_bench


def test_all_ten_plots_render_from_synthetic_rows(tmp_path):
    make_bench(tmp_path / "b")
    out = plots.render_all(tmp_path / "b", tmp_path / "p")
    assert len(out) == 10 and all(p.stat().st_size > 0 for p in out)
    assert load_policy(tmp_path / "b/policies/M0.pt")  # the layout the plots read
