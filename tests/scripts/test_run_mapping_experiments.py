import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "run_mapping_experiments", Path(__file__).resolve().parents[2] / "scripts/run_mapping_experiments.py"
)
rme = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rme)


def run(tmp_path, exp, **kw):
    argv = ["--exp", exp, "--out", str(tmp_path), "--plots", str(tmp_path / "plots")]
    for k, v in kw.items():
        argv += [f"--{k}", str(v)]
    return rme.main(argv)


def test_e1_reports_p99_and_raw(tmp_path):
    r = run(tmp_path, "M1-E1", frames=6)
    t = r["timing"]
    assert t["downsampled_ms"]["p99"] > 0 and t["raw_ms"]["p99"] > 0
    assert "load_avg" in r and len(r["load_avg"]) == 3
    assert "p99" in (tmp_path / "M1-E1.md").read_text()


def test_e7_noise_levels_in_output(tmp_path):
    r = run(tmp_path, "M1-E7", seeds="0:1")
    assert sorted(r["noise_levels_m"]) == [0.1, 0.3, 1.0]
    md = (tmp_path / "M1-E7.md").read_text()
    assert all(s in md for s in ("0.1", "0.3", "1.0"))


def test_skip_reasons_recorded(tmp_path, monkeypatch):
    r = run(tmp_path, "M1-E3", seeds="0:1")
    assert any("KITTI" in s or "SemanticKITTI" in s for s in r["skipped"])
    assert any("pypatchworkpp" in s for s in r["skipped"])
    monkeypatch.setattr(rme, "HAVE_LIDAR2D", False)
    r = run(tmp_path, "M1-E2", seeds="0:1")
    assert any(s.startswith("skipped: ") and "lidar2d" in s for s in r["skipped"])
    assert "Skipped" in (tmp_path / "M1-E2.md").read_text()


def test_unknown_exp_errors(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, "M1-E99")
