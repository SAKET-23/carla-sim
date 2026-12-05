import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    "backend": "litesim",
    "methods": [{"name": "m", "source": "constant"}],
    "scenarios": [{"family": "nominal", "seeds": [100000, 2]}],
}


def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def tmp_git(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(CFG))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _main(monkeypatch, *extra):
    spec = importlib.util.spec_from_file_location("eval_policy_mod", ROOT / "scripts/eval_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []

    def fake(cfg, d, **k):
        calls.append(k)
        (d / "report.md").write_text("")
        return SimpleNamespace(rows=[])

    monkeypatch.setattr(mod, "run_benchmark", fake)
    monkeypatch.setattr(sys, "argv", ["eval_policy.py", "--bench", "bench.yaml", "--heldout", *extra])
    return mod, calls


def _refused(monkeypatch, tmp_git):
    mod, calls = _main(monkeypatch, "--out", "results/litesim/heldout")
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 1 and not calls
    return tmp_git / "results/litesim/heldout"


def test_heldout_refuses_dirty_tree(tmp_git, monkeypatch):
    _git(tmp_git, "tag", "bench-litesim-x")
    (tmp_git / "bench.yaml").write_text("changed: 1\n")
    assert not _refused(monkeypatch, tmp_git).exists()


def test_heldout_refuses_without_bench_tag(tmp_git, monkeypatch):
    _git(tmp_git, "tag", "other-tag")
    assert not _refused(monkeypatch, tmp_git).exists()


def test_heldout_refuses_second_run(tmp_git, monkeypatch):
    _git(tmp_git, "tag", "bench-litesim-x")
    (tmp_git / "results/litesim/heldout").mkdir(parents=True)
    _refused(monkeypatch, tmp_git)


def test_heldout_refuses_when_ledger_has_the_purpose(tmp_git, monkeypatch):
    _git(tmp_git, "tag", "bench-litesim-x")
    (tmp_git / "results").mkdir()
    (tmp_git / "results/heldout_ledger.jsonl").write_text('{"purpose": "x1 litesim legacy stack"}\n')
    _git(tmp_git, "add", ".")
    _git(tmp_git, "commit", "-qm", "ledger")
    _git(tmp_git, "tag", "-f", "bench-litesim-x")
    assert not _refused(monkeypatch, tmp_git).exists()


def test_eval_policy_heldout_passes_heldout_ok(tmp_git, monkeypatch):
    _git(tmp_git, "tag", "bench-litesim-x")
    mod, calls = _main(monkeypatch, "--out", "results/litesim/heldout")
    mod.main()
    assert calls[0]["heldout_ok"] is True and calls[0]["purpose"] == "x1 litesim legacy stack"
