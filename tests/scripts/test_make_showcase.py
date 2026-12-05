import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/make_showcase.py"
_SPEC = importlib.util.spec_from_file_location("make_showcase", _SCRIPT)
ms = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ms)

BG = (18, 18, 22)


def _img(color):
    return Image.new("RGB", (64, 48), color)


def test_compose_frame_size():
    out = ms.compose_frame({k: _img((200, 30, 30)) for k in ms.LAYERS})
    assert out.size == (1920, 1080)


def test_missing_layer_is_labelled():
    layers = {k: _img((200, 30, 30)) for k in ms.LAYERS}
    layers["depth"] = None
    with mock.patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
        ms.compose_frame(layers)
    assert any("layer not recorded" in c.args for c in text.call_args_list)
    full = ms.compose_frame({k: _img((200, 30, 30)) for k in ms.LAYERS})
    miss = ms.compose_frame(layers)
    assert miss.getpixel((320, 810)) != full.getpixel((320, 810))
    assert miss.getpixel((320, 810)) != BG  # tile is drawn, not blank background


def test_frames_aligned_by_tick(tmp_path):
    for layer, n in (("rgb", 5), ("depth", 2)):
        (tmp_path / layer).mkdir()
        for t in range(n):
            _img((t * 40, 0, 0)).save(tmp_path / layer / f"{t:06d}.jpg")
    frames = {layer: ms.layer_frames(tmp_path, layer) for layer in ("rgb", "depth")}
    assert ms.n_ticks(frames) == 5
    assert [ms.frame_at(frames["depth"], t).stem for t in range(5)] == ["000000", "000001"] + ["000001"] * 3
    assert ms.frame_at([], 0) is None


def test_cli_help():
    r = subprocess.run([sys.executable, str(_SCRIPT), "--help"], check=False, capture_output=True)
    assert r.returncode == 0
