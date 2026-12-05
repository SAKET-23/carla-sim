"""Compose a showcase video from a run's per-layer frame dirs (<run>/<layer>/%06d.jpg) on a 2 x 3 grid. Needs ffmpeg."""

import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_spec = importlib.util.spec_from_file_location("make_video", Path(__file__).with_name("make_video.py"))
mv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mv)

LAYERS = ("rgb", "bev_costmap", "tracks_predictions", "depth", "lidar", "supervisor_hud")
BG, PLACEHOLDER = (18, 18, 22), (60, 60, 72)


def compose_frame(
    layer_images: dict[str, Image.Image | None], size: tuple[int, int] = (1920, 1080)
) -> Image.Image:
    """Grid of LAYERS (3 columns, 2 rows). A missing layer is a labelled placeholder tile."""
    out = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(out)
    tw, th = size[0] // 3, size[1] // 2
    font = ImageFont.load_default(size=max(12, th // 18))
    for n, name in enumerate(LAYERS):
        x, y = (n % 3) * tw, (n // 3) * th
        img = layer_images.get(name)
        if img is None:
            d.rectangle([x + 4, y + 4, x + tw - 4, y + th - 4], fill=PLACEHOLDER)
            d.text((x + tw // 2, y + th // 2), "layer not recorded", fill="white", font=font, anchor="mm")
        else:
            img = img.convert("RGB")
            k = min((tw - 8) / img.width, (th - 8) / img.height)
            img = img.resize((int(img.width * k), int(img.height * k)))
            out.paste(img, (x + (tw - img.width) // 2, y + (th - img.height) // 2))
        d.text((x + 12, y + 8), name, fill="white", font=font)
    return out


def layer_frames(run: Path, layer: str) -> list[tuple[int, Path]]:
    """(tick, file) of a layer, by tick; frames.csv rows if the run has them, else the jpg file stems."""
    if (run / "frames.csv").exists():
        rows = [(t, f) for f, t, _ in mv.load_frames(run, layer, 10**9)]
        if rows:
            return rows
    return sorted((int(p.stem), p) for p in (run / layer).glob("*.jpg"))


def n_ticks(frames: dict[str, list]) -> int:
    return max((fr[-1][0] + 1 for fr in frames.values() if fr), default=0)


def frame_at(frames: list[tuple[int, Path]], tick: int) -> Path | None:
    """Last frame at or before `tick` (the first one before it starts); None for an empty layer."""
    best = None
    for t, p in frames:
        if t > tick and best is not None:
            break
        best = p
    return best


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default=",".join(LAYERS), help="comma list; others are drawn as not recorded")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--keyframes", type=Path, help="also save start/middle/end PNGs into this directory")
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args(argv)
    want = a.layers.split(",")
    bad = [k for k in want if k not in LAYERS]
    if bad:
        ap.error(f"unknown layers {bad}; choose from {LAYERS}")
    frames = {k: layer_frames(a.run, k) if k in want else [] for k in LAYERS}
    n = n_ticks(frames)
    if n == 0:
        raise SystemExit(f"no frames for {want} in {a.run}")
    keys = {0: "start", n // 2: "middle", n - 1: "end"}
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(n):
            imgs = {k: (Image.open(p) if (p := frame_at(fr, t)) else None) for k, fr in frames.items()}
            img = compose_frame(imgs)
            img.save(f"{tmp}/{t:06d}.jpg", quality=92)
            if a.keyframes and t in keys:
                a.keyframes.mkdir(parents=True, exist_ok=True)
                img.save(a.keyframes / f"{keys[t]}.png")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(mv.ffmpeg_cmd(f"{tmp}/%06d.jpg", a.fps, a.out), check=True)
    if a.gif:
        mv.make_gif(a.out, a.out.with_suffix(".gif"))
    print(f"{n} frames -> {a.out}")


if __name__ == "__main__":
    main()
