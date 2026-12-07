"""Render an evidence pack (run_scenario.py --evidence) to a 1920x1080 layout video, key-frame PNGs and plots.

  render_evidence.py --pack DIR --layout L1 --out DIR/video/L1.mp4 [--start TICK --end TICK]
Key frames go to DIR/frames/, plots to DIR/plots/ (pass --no-extras to skip). Needs ffmpeg (Mac: /opt/homebrew/bin/ffmpeg).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_video import ffmpeg_cmd

from hybrid_av.viz.evidence.outputs import write_keyframes, write_plots
from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.render import LAYOUTS, render_frame


def render(
    pack_dir: Path, layout: str, out: Path, start: int | None = None, end: int | None = None, extras=True
) -> Path:
    pack = Pack(pack_dir)
    ticks = [k for k in pack.ticks() if (start is None or k >= start) and (end is None or k <= end)]
    if not ticks:
        raise SystemExit("no recorded ticks in that range")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / (pack.manifest["dt"] * pack.manifest["record_every"])  # real-time playback
    with tempfile.TemporaryDirectory() as tmp:
        for i, k in enumerate(ticks):
            render_frame(pack, layout, k)[0].save(f"{tmp}/{i:06d}.jpg", quality=92)
        subprocess.run(ffmpeg_cmd(f"{tmp}/%06d.jpg", fps, out), check=True, capture_output=True)
    if extras:
        write_keyframes(pack, layout, ticks, pack_dir / "frames")
        write_plots(pack, pack_dir / "plots")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--no-extras", action="store_true", help="skip key-frame PNGs and plots")
    a = ap.parse_args(argv)
    print(render(a.pack, a.layout, a.out, a.start, a.end, not a.no_extras))


if __name__ == "__main__":
    main()
