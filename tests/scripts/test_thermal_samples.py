import importlib.util
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_thermal_samples_writes_three_images(tmp_path):
    _load("thermal_samples").main(["--out", str(tmp_path)])
    for n in ("day", "night", "fog"):
        assert Image.open(tmp_path / f"{n}.png").size == (640, 360)


def test_ids_match():
    ids_match = _load("check_instance_ids").ids_match
    assert ids_match({5, 7}, {5, 7, 9})
    assert not ids_match({5, 7}, {1, 2})
