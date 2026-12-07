import importlib.util
import shutil
from pathlib import Path

import pytest

from tests.viz.evidence.synth import make_pack

_S = Path(__file__).resolve().parents[3] / "scripts/render_evidence.py"
needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").exists()), reason="no ffmpeg"
)


def _mod():
    spec = importlib.util.spec_from_file_location("render_evidence", _S)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@needs_ffmpeg
def test_cli_writes_video_keyframes_and_plots(tmp_path):
    make_pack(tmp_path)
    out = tmp_path / "video" / "L1.mp4"
    _mod().main(["--pack", str(tmp_path), "--layout", "L1", "--out", str(out), "--start", "2", "--end", "8"])
    assert out.stat().st_size > 1000
    frames = {p.name for p in (tmp_path / "frames").glob("*.png")}
    assert {"L1_start.png", "L1_critical.png", "L1_end.png"} <= frames
    assert (tmp_path / "plots/cross_track.png").is_file()
