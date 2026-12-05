import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "render_readme_results.py"
spec = importlib.util.spec_from_file_location("render_readme_results", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def _cell(score):
    ci = {"mean": score, "ci95": [score - 1, score + 1]}
    return {
        "n": 50,
        "crashed": 0,
        "collisions_total": 3,
        "driving_score": ci,
        "route_completion": {"mean": 1.0, "ci95": [1.0, 1.0]},
        "off_road": {"mean": 0.0, "ci95": [0.0, 0.0]},
    }


def make_results(root: Path, score=77.0, measured=12, with_x3=True):
    (root / "litesim/heldout").mkdir(parents=True)
    (root / "litesim/heldout/summary.json").write_text(json.dumps({"base_policy": {"nominal": _cell(score)}}))
    if with_x3:
        (root / "x3/tracking").mkdir(parents=True)
        (root / "x3/tracking/T-01.json").write_text(
            json.dumps(
                {
                    "exp": "T-01",
                    "title": "Solve time",
                    "bar": "< 10",
                    "verdict": "fail",
                    "checks": [{"name": "p99", "value": measured, "bar": "< 10", "outcome": "FAILED"}],
                }
            )
        )
    return root


def wrap(block: str) -> str:
    return f"intro\n{BEGIN}\n{block}\n{END}\nouter\n"


def run_check(readme: Path, results: Path) -> int:
    cmd = [sys.executable, str(SCRIPT), "--check", "--readme", str(readme), "--results", str(results)]
    return subprocess.run(cmd, check=False, capture_output=True).returncode


def test_readme_block_matches_results(tmp_path):
    res = make_results(tmp_path / "results")
    readme = tmp_path / "README.md"
    readme.write_text(wrap(mod.render(res)))
    assert run_check(readme, res) == 0
    (res / "litesim/heldout/summary.json").write_text(json.dumps({"base_policy": {"nominal": _cell(78.0)}}))
    assert run_check(readme, res) == 1


def test_missed_target_is_printed(tmp_path):
    out = mod.render(make_results(tmp_path / "results"))
    row = next(line for line in out.splitlines() if "Solve time" in line)
    assert "MISSED" in row and "12" in row


def test_not_measured_is_printed(tmp_path):
    out = mod.render(make_results(tmp_path / "results", with_x3=False))
    assert "not measured yet" in out
    for line in out.splitlines():
        if line.startswith("|"):
            assert all(c.strip() for c in line.strip("|").split("|"))


def test_no_heldout_in_sample_mixing(tmp_path):
    out = mod.render(make_results(tmp_path / "results"))
    for line in out.splitlines():
        if line.startswith("|"):
            assert not ("held-out" in line.lower() and "dev" in line.lower())
    assert "LiteSim held-out" in out and "CARLA held-out" in out


def test_readme_has_no_forbidden_paths():
    text = (ROOT / "README.md").read_text()
    assert "Plan/" not in text and "docs/" not in text
    assert BEGIN in text and END in text


def test_theoretical_failure_is_not_missed(tmp_path):
    res = make_results(tmp_path / "results")
    f = res / "x3/tracking/T-01.json"
    d = json.loads(f.read_text())
    d["checks"][0]["outcome"] = "THEORETICAL FAILURE"
    f.write_text(json.dumps(d))
    row = next(x for x in mod.render(res).splitlines() if "Solve time" in x)
    assert "theoretical" in row and "MISSED" not in row
