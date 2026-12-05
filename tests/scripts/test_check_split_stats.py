import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs/perception/dataset_regen.yaml").read_text())
G3 = (
    "train: 6400 frames  classes {'Car': 9533, 'Cyclist': 775, 'Pedestrian': 12}\n"
    "val: 800 frames  classes {'Car': 1200, 'Cyclist': 90, 'Pedestrian': 62}\n"
    "test: 1000 frames  classes {'Car': 1500, 'Cyclist': 50, 'Pedestrian': 31}\n"
)


def _mod():
    spec = importlib.util.spec_from_file_location("check_split_stats", ROOT / "scripts/check_split_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ok(ped_train=3000):
    return (
        f"train: 6400 frames  classes {{'Car': 9000, 'Cyclist': 800, 'Pedestrian': {ped_train}}}\n"
        "val: 800 frames  classes {'Car': 1, 'Pedestrian': 150}\n"
        "test: 1000 frames  classes {'Car': 1, 'Pedestrian': 150}\n"
    )


def test_current_g3_stats_fail_pedestrian_target():
    fails = _mod().check_stats(G3, CFG)
    for split in ("train", "val", "test"):
        assert any(split in f and "Pedestrian" in f for f in fails)


def test_check_stats_passes_when_targets_met():
    mod = _mod()
    assert mod.check_stats(_ok(), CFG) == []
    assert mod.check_stats(_ok(2999), CFG)


def test_check_split_stats_cli_exit_code(tmp_path):
    (tmp_path / "g3.txt").write_text(G3)
    (tmp_path / "ok.txt").write_text(_ok())
    cmd = [
        sys.executable,
        str(ROOT / "scripts/check_split_stats.py"),
        "--config",
        str(ROOT / "configs/perception/dataset_regen.yaml"),
    ]
    assert (
        subprocess.run(
            [*cmd, "--stats", str(tmp_path / "g3.txt")], capture_output=True, check=False
        ).returncode
        == 1
    )
    assert (
        subprocess.run(
            [*cmd, "--stats", str(tmp_path / "ok.txt")], capture_output=True, check=False
        ).returncode
        == 0
    )
