import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "find_maneuver_sites", Path(__file__).resolve().parents[2] / "scripts" / "find_maneuver_sites.py"
)


def _load():
    mod = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(mod)
    return mod


def test_dry_run_prints_the_plan_without_carla(capsys):
    assert _load().main(["--town", "Town04_Opt", "--site", "highway", "--dry-run"]) == 0
    assert "Town04_Opt" in capsys.readouterr().out


def test_no_match_exits_nonzero(fake_carla, capsys):
    assert _load().main(["--town", "Town03_Opt", "--site", "left_turn"]) == 1  # the fake map has no junctions
    assert "no left_turn site" in capsys.readouterr().out
