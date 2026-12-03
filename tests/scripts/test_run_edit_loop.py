import importlib.util
import json
import sys
from pathlib import Path

from hybrid_av.weightspace.editors.base import Attempt
from hybrid_av.weightspace.loop import EditLoopResult

_spec = importlib.util.spec_from_file_location("run_edit_loop", "scripts/run_edit_loop.py")
rel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)


def _run(monkeypatch, tmp_path, draws, extra):
    """draws: (accepted, ood, retention) per draw; ood None = rejected by a static gate (no summary)."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"edits": [{"tensor": "fc1.bias", "index": [0], "op": "set", "value": 1.0,
                                           "rationale": "r"}], "hypothesis": "h", "expected_effect": "e"}))  # fmt: skip

    def fake_loop(bundle, editor, cfg, out):
        k = int(Path(out).name.split("_")[1])
        acc, ood, ret = draws[k]
        Path(out).mkdir(parents=True)
        (Path(out) / "summary.json").write_text(json.dumps({"accepted": acc, "marker": k}))
        s = {} if ood is None else {"ood_success_rate": ood, "nominal_mean_score": ret}
        return EditLoopResult(acc, None, [Attempt(1, None, [], s)], None)

    monkeypatch.setattr(rel, "run_edit_loop", fake_loop)
    out = tmp_path / "out"
    argv = ["x", "--bundle", "b", "--editor", "random_sparse", "--reference-plan", str(plan),
            "--out", str(out), "--draws", str(len(draws)), *extra]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    rel.main()
    return out


def test_select_best_writes_accepted_draw_with_highest_ood(tmp_path, monkeypatch):
    out = _run(
        monkeypatch, tmp_path, [(False, 0.95, 90), (True, 0.9, 90), (True, 0.85, 99)], ["--select", "best"]
    )
    assert json.loads((out / "best/summary.json").read_text())["marker"] == 1
    assert json.loads((out / "best/summary.json").read_text())["accepted"] is True


def test_select_best_without_acceptance_flags_not_accepted(tmp_path, monkeypatch):
    out = _run(monkeypatch, tmp_path, [(False, 0.3, 90), (False, 0.6, 80), (False, 0.6, 85), (False, None, 0)],
               ["--select", "best"])  # fmt: skip
    s = json.loads((out / "best/summary.json").read_text())
    assert s["marker"] == 2 and s["accepted"] is False


def test_default_select_is_unchanged(tmp_path, monkeypatch):
    out = _run(monkeypatch, tmp_path, [(False, 0.3, 90), (True, 0.9, 90)], [])
    assert json.loads((out / "draws_summary.json").read_text()) == {"draws": 2, "accepted": 1}
    assert not (out / "best").exists()
