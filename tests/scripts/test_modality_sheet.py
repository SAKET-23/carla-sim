import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("modality_sheet", ROOT / "scripts/modality_sheet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_modality_sheet_captions():
    ms = _load()
    names = ["rgb", "depth", "stereo_depth", "thermal", "lidar_bev", "radar"]
    panels = {n: np.full((90 + 10 * i, 160, 3), 40 * i, np.uint8) for i, n in enumerate(names)}
    img, caps = ms.compose_sheet(panels)
    assert any("synthetic proxy" in c for c in caps) and len(caps) == 6
    assert caps[3].startswith("thermal") and "synthetic proxy" in caps[3]
    assert img.shape == (2 * 360, 3 * 640, 3)


def test_modality_sheet_cli_demo(tmp_path):
    ms = _load()
    ms.main(["--demo", str(tmp_path / "frame")])
    ms.main(["--frame", str(tmp_path / "frame"), "--out", str(tmp_path / "sheet.png")])
    assert Image.open(tmp_path / "sheet.png").size == (1920, 720)
