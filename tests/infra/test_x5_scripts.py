import re
import subprocess

import pytest

from tests.infra.g1util import ROOT, calls, run, stub

X5 = ROOT / "infra" / "runpod" / "x5"
SCRIPTS = (
    "preflight.sh",
    "gen_det.sh",
    "gen_seg.sh",
    "train_seg.sh",
    "finetune_pp.sh",
    "paint_all.sh",
    "scenarios.sh",
)
TRAINING = {"train_seg.sh": ["train"], "finetune_pp.sh": ["widen"], "paint_all.sh": []}


def _code(name):
    return [ln for ln in (X5 / name).read_text().splitlines() if not ln.lstrip().startswith("#")]


@pytest.mark.parametrize("name", [*SCRIPTS, "common.sh"])
def test_x5_scripts_pass_bash_n(name):
    assert subprocess.run(["bash", "-n", str(X5 / name)], capture_output=True, check=False).returncode == 0


@pytest.mark.parametrize("name", TRAINING)
def test_training_scripts_refuse_with_carla_running(name):
    code = "\n".join(_code(name))
    assert "pgrep -f CarlaUE4 && exit 1" in code
    assert code.index("pgrep -f CarlaUE4 && exit 1") < code.index("python")


@pytest.mark.parametrize("name", TRAINING)
def test_training_scripts_exit_before_python_when_carla_runs(tmp_path, name):
    bin_ = tmp_path / "bin"
    stub(bin_, "pgrep", "exit 0")  # a CarlaUE4 process exists
    stub(bin_, "python", "exit 0")
    r = run(X5 / name, TRAINING[name], {"LOGS": str(tmp_path / "logs")}, bin_)
    assert r.returncode == 1 and "CarlaUE4 is running" in r.stderr
    assert calls(bin_, "python") == []


def test_paint_all_dry_plan(tmp_path):
    bin_ = tmp_path / "bin"
    stub(bin_, "pgrep", "exit 1")
    r = run(X5 / "paint_all.sh", [], {"X5_DRY": "1", "DATA": "/d", "REPO": "/r", "LOGS": str(tmp_path)}, bin_)
    assert r.returncode == 0, r.stderr
    paint, prep = [ln for ln in r.stdout.splitlines() if ln.startswith("dry:")]
    assert (
        "paint_dataset.py --data /d/det --mode scores --depth-gate" in paint
        and "--out /d/det_scores" in paint
    )
    assert "prepare_pcdet.py --data /d/det_scores --num-features 13" in prep


def test_finetune_widen_dry_plan(tmp_path):
    bin_ = tmp_path / "bin"
    stub(bin_, "pgrep", "exit 1")
    r = run(X5 / "finetune_pp.sh", ["widen"], {"X5_DRY": "1", "MODELS": "/m", "LOGS": str(tmp_path)}, bin_)
    assert (
        "widen_checkpoint.py --src /m/checkpoints/pointpillars.pth --dst /m/checkpoints/pointpillars_w9.pth --extra 9"
        in r.stdout
    )


def test_x5_scripts_have_no_secrets():
    for name in (*SCRIPTS, "common.sh"):
        assert not re.search(r"api[_-]?key|token|secret|\bKEY=", (X5 / name).read_text(), re.IGNORECASE), name


def test_preflight_checks_towns():
    s = (X5 / "preflight.sh").read_text()
    assert "get_available_maps" in s and "Town06" in s and "Town07" in s
