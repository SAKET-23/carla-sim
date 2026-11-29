"""Turn a recorded CARLA run (run_scenario.py --record DIR) into an MP4 with a HUD. Runs on the Mac (needs ffmpeg).

DIR holds trace.npz, metrics.json, frames.csv and <view>/%06d.jpg. HUD values come from the trace row whose
index equals the frame's tick.
"""

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
_NAMES = ["", "collision", "collision", "collision", "red light", "stop sign", "off road"]


def _font(size: int):
    return ImageFont.load_default(size=size)


def load_frames(run: Path, view: str, n_rows: int) -> list[tuple[Path, int, float]]:
    """(file, tick, sim_time) of the view's frames that have a trace row, ordered by tick."""
    with (run / "frames.csv").open() as f:
        rows = [
            (run / r["file"], int(r["tick"]), float(r["sim_time"]))
            for r in csv.DictReader(f)
            if r["view"] == view
        ]
    return sorted((r for r in rows if r[1] < n_rows), key=lambda r: r[1])


def _bar(d, x, y, w, h, frac, color, label, font):
    d.rectangle([x, y, x + w, y + h], outline=(255, 255, 255, 160))
    d.rectangle([x, y, x + w * max(0.0, min(1.0, frac)), y + h], fill=color)
    d.text((x + w + 8, y - 2), label, fill="white", font=font)


def draw_hud(
    img: Image.Image, tr: dict, i: int, title: str, final: str, pip: Image.Image | None = None
) -> Image.Image:
    """Overlay the HUD for trace row `i` on a copy of `img`."""
    img = img.convert("RGBA")
    w, h = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    big, small = _font(int(h * 0.055)), _font(int(h * 0.027))
    d.rectangle([0, 0, w, int(h * 0.075)], fill=(0, 0, 0, 150))
    d.text((16, int(h * 0.01)), title, fill="white", font=small)
    d.text((w - 16, int(h * 0.01)), final, fill="white", font=small, anchor="ra")
    py, px = h - int(h * 0.20), 16
    d.rectangle([0, py - 10, int(w * 0.40), h], fill=(0, 0, 0, 150))
    d.text((px, py), f"{tr['vx'][i] * 3.6:5.1f} km/h", fill="white", font=big)
    bw, bh, y = int(w * 0.16), int(h * 0.016), py + int(h * 0.075)
    steer = float(tr["steer"][i])
    d.rectangle([px, y, px + bw, y + bh], outline=(255, 255, 255, 160))
    sx = sorted((px + bw / 2, px + bw / 2 + steer * bw / 2))  # left steer draws leftwards from the centre
    d.rectangle([sx[0], y, sx[1], y + bh], fill=(90, 170, 255))
    d.text((px + bw + 8, y - 2), f"steer {steer:+.2f}", fill="white", font=small)
    _bar(
        d,
        px,
        y + bh + 8,
        bw,
        bh,
        float(tr["throttle"][i]),
        (80, 200, 120),
        f"throttle {tr['throttle'][i]:.2f}",
        small,
    )
    _bar(
        d,
        px,
        y + 2 * bh + 16,
        bw,
        bh,
        float(tr["brake"][i]),
        (230, 80, 80),
        f"brake {tr['brake'][i]:.2f}",
        small,
    )
    d.text((int(w * 0.30), py + int(h * 0.075)), f"MPC {tr['solve_ms'][i]:.0f} ms", fill="white", font=small)
    frac = float(tr["route_s"][i]) / max(float(tr["route_s"][-1]), 1e-9)
    _bar(d, px, y + 3 * bh + 24, int(w * 0.34), bh, frac, (255, 200, 60), f"{100 * frac:.0f}%", small)
    code = int(tr["infraction"][i])
    if code:
        d.rectangle([w // 2 - 160, int(h * 0.09), w // 2 + 160, int(h * 0.09) + 44], fill=(200, 30, 30, 220))
        d.text(
            (w // 2, int(h * 0.09) + 22),
            f"INFRACTION: {_NAMES[min(code, len(_NAMES) - 1)]}",
            fill="white",
            font=small,
            anchor="mm",
        )
    img = Image.alpha_composite(img, ov)
    if pip is not None:
        pw = int(w * 0.25)
        p = pip.convert("RGB").resize((pw, int(pw * pip.height / pip.width)))
        img.paste(p, (w - pw - 16, int(h * 0.09)))
    return img.convert("RGB")


def ffmpeg_cmd(pattern: str, fps: float, out: Path) -> list[str]:
    return [
        FFMPEG, "-y", "-loglevel", "error", "-framerate", f"{fps:.4f}", "-i", pattern,
        "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]  # fmt: skip


def gif_cmd(video: Path, gif: Path, width: int) -> list[str]:
    vf = f"fps=10,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    return [FFMPEG, "-y", "-loglevel", "error", "-t", "12", "-i", str(video), "-vf", vf, str(gif)]


def make_gif(video: Path, gif: Path, max_bytes: int = 6_000_000) -> None:
    for width in (480, 360, 280):
        subprocess.run(gif_cmd(video, gif, width), check=True)
        if gif.stat().st_size <= max_bytes:
            return
    raise SystemExit(f"{gif} still above {max_bytes} bytes at the smallest width")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--view", default="chase")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
    ap.add_argument("--preview-gif", type=Path)
    ap.add_argument("--title", help="title strip text (default: scenario, seed and run directory)")
    a = ap.parse_args(argv)
    tr = dict(np.load(a.run / "trace.npz"))
    meta = json.loads((a.run / "metrics.json").read_text())
    frames = load_frames(a.run, a.view, len(tr["t"]))
    if len(frames) < 2:
        raise SystemExit(f"fewer than 2 {a.view} frames with a trace row in {a.run}")
    bev = {t: f for f, t, _ in load_frames(a.run, "bev", len(tr["t"]))} if a.view != "bev" else {}
    title = a.title or f"{meta['scenario']} seed {meta['seed']} - {a.run.name}"
    final = f"completion {100 * meta['route_completion']:.0f}%   score {meta['driving_score']:.0f}"
    dt = float(np.median(np.diff([f[2] for f in frames])))
    with tempfile.TemporaryDirectory() as tmp:
        for n, (path, tick, _) in enumerate(frames):
            pip = Image.open(bev[tick]) if tick in bev else None
            draw_hud(Image.open(path), tr, tick, title, final, pip).save(f"{tmp}/{n:06d}.jpg", quality=92)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(ffmpeg_cmd(f"{tmp}/%06d.jpg", a.speed / dt, a.out), check=True)
    if a.preview_gif:
        make_gif(a.out, a.preview_gif)
    print(f"{len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
