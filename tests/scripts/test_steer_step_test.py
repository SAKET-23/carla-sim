import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "steer_step_test", Path(__file__).resolve().parents[2] / "scripts" / "steer_step_test.py"
)


def _load():
    mod = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(mod)
    return mod


def test_dry_run_needs_no_fixture_file(capsys):
    mod = _load()
    mod.main(["--dry-run"])
    assert "Town04_Opt" in capsys.readouterr().out
    rc = mod.straight_route()
    assert set(rc) == {"town", "start", "goal"} and len(rc["start"]) == 4
