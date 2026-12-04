import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("trackeval")  # eval extra

from hybrid_av.config import load_dataclass
from hybrid_av.tracking.imm import ImmConfig

_SPEC = importlib.util.spec_from_file_location(
    "run_tracking_experiments", Path(__file__).resolve().parents[2] / "scripts/run_tracking_experiments.py"
)
rte = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rte)


def test_trk01_runs_and_passes(tmp_path):
    rte.main(["--exp", "TRK-01", "--out", str(tmp_path), "--seeds", "0:50"])
    r = json.loads((tmp_path / "TRK-01.json").read_text())
    assert r["verdict"] == "pass" and r["n_states"] == 50


def test_trk03_writes_yaml_matching_dataclass(tmp_path):
    grid = {"pi_diag": (0.9,), "q_v": (1.0,), "q_psi": (1.0,), "q_jerk": (1.0, 4.0), "q_psidd": (1.0,)}
    best, _ = rte.trk03(range(2), range(100, 102), grid, tmp_path / "imm.yaml")
    assert load_dataclass(ImmConfig, tmp_path / "imm.yaml") == best
    assert dataclasses.is_dataclass(best)


def test_results_markdown_has_pass_bar(tmp_path):
    rte.main(["--exp", "TRK-01", "--out", str(tmp_path), "--seeds", "0:5"])
    md = (tmp_path / "TRK-01.md").read_text()
    assert "Pass bar" in md and "PASSED" in md


def test_exp_unknown_id_errors(tmp_path):
    with pytest.raises(SystemExit):
        rte.main(["--exp", "TRK-99", "--out", str(tmp_path)])
