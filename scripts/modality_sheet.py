"""2x3 modality sheet: RGB, CARLA depth, stereo depth, thermal (synthetic proxy), LiDAR BEV, radar points.

modality_sheet.py --frame DIR --out sheet.png   DIR holds rgb.png, thermal.png, depth.npy, stereo_depth.npy
(metres), lidar.npy (N, >=2: x, y) and radar.npy (N, >=2: x, y).
modality_sheet.py --demo DIR                    writes a synthetic DIR (no CARLA needed).
modality_sheet.py --dvs OUT                     writes sample event frames from a synthetic moving square.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hybrid_av.config import load_dataclass
from hybrid_av.sensors.dvs import events_to_frame
from hybrid_av.sensors.thermal import ThermalConfig, render_lwir, temperature_image

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 360
CAPTIONS = {
    "rgb": "RGB",
    "depth": "CARLA depth",
    "stereo_depth": "stereo depth (SGBM)",
    "thermal": "thermal (synthetic proxy)",
    "lidar_bev": "LiDAR BEV",
    "radar": "radar points",
}


def compose_sheet(panels: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    sheet = Image.new("RGB", (3 * W, 2 * H))
    caps = [CAPTIONS[k] for k in CAPTIONS]
    for i, k in enumerate(CAPTIONS):
        im = Image.fromarray(panels[k]).convert("RGB").resize((W, H))
        ImageDraw.Draw(im).text((6, 4), caps[i], fill=(255, 255, 0))
        sheet.paste(im, ((i % 3) * W, (i // 3) * H))
    return np.asarray(sheet), caps


def _depth_img(d: np.ndarray, far: float = 60.0) -> np.ndarray:
    g = (255 * (1 - np.clip(np.nan_to_num(d, nan=far), 0, far) / far)).astype(np.uint8)
    return np.stack([g, g, g], -1)


def _points_img(p: np.ndarray, rng_m: float = 40.0) -> np.ndarray:
    """Top-down: ego at the bottom centre, x forward (up), y left."""
    im = np.zeros((H, W, 3), np.uint8)
    u = (W / 2 - p[:, 1] / rng_m * (H / 2)).astype(int)
    v = (H - p[:, 0] / rng_m * H).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    for du in (0, 1):
        for dv in (0, 1):
            im[np.clip(v[ok] + dv, 0, H - 1), np.clip(u[ok] + du, 0, W - 1)] = (0, 255, 0)
    return im


def load_frame(d: Path) -> dict[str, np.ndarray]:
    img = lambda n: np.asarray(Image.open(d / n).convert("RGB"))
    return {
        "rgb": img("rgb.png"),
        "depth": _depth_img(np.load(d / "depth.npy")),
        "stereo_depth": _depth_img(np.load(d / "stereo_depth.npy")),
        "thermal": img("thermal.png"),
        "lidar_bev": _points_img(np.load(d / "lidar.npy")),
        "radar": _points_img(np.load(d / "radar.npy")),
    }


def make_demo(d: Path) -> None:
    """Synthetic scene (ground, sky, one car, one pedestrian); stereo depth = depth with holes and noise."""
    rng = np.random.default_rng(0)
    cfg = load_dataclass(ThermalConfig, ROOT / "configs/sensors/thermal.yaml")
    tag = np.full((H, W), 1, np.uint8)  # road
    tag[: H // 3] = 11  # sky
    inst = np.zeros((H, W), np.uint16)
    tag[170:260, 360:520], inst[170:260, 360:520] = 14, 1
    tag[160:280, 160:200], inst[160:280, 160:200] = 12, 2
    depth = np.where(tag == 11, np.nan, 60.0 - 0.15 * np.arange(H)[:, None] * np.ones((1, W)))
    depth[170:260, 360:520], depth[160:280, 160:200] = 18.0, 9.0
    stereo = depth + rng.normal(0, 0.4, depth.shape)
    stereo[rng.random(depth.shape) < 0.15] = np.nan
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[...] = (90, 90, 95)
    rgb[tag == 11], rgb[tag == 14], rgb[tag == 12] = (135, 190, 235), (180, 40, 40), (230, 200, 60)
    th = render_lwir(temperature_image(tag, inst, {1: 8.0}, 70.0, cfg), 0.0, cfg, rng)
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(d / "rgb.png")
    Image.fromarray((th >> 8).astype(np.uint8)).convert("RGB").save(d / "thermal.png")
    np.save(d / "depth.npy", depth)
    np.save(d / "stereo_depth.npy", stereo)
    car = np.column_stack([rng.uniform(16, 20, 150), rng.uniform(-1, 1, 150)])
    ped = np.column_stack([rng.uniform(8.5, 9.5, 30), rng.uniform(2, 2.5, 30)])
    np.save(d / "lidar.npy", np.vstack([car, ped]))
    np.save(d / "radar.npy", np.array([[18.0, 0.0], [9.0, 2.2], [30.0, -3.0]]))


def make_dvs_samples(out: Path, hw=(120, 160), window_s=0.02) -> None:
    """A square moving right at 2 px/ms: leading edge positive, trailing edge negative."""
    out.mkdir(parents=True, exist_ok=True)
    ev = []
    for k in range(60):  # 1 ms steps
        x = 20 + 2 * k
        for y in range(50, 70):
            ev += [[x + 10, y, k * 1e-3, 1], [x - 10, y, k * 1e-3, -1]]
    ev = np.array(ev, float)
    for name, w in (("short", window_s / 4), ("long", window_s)):
        f = events_to_frame(ev, hw, w)
        im = np.zeros((*hw, 3), np.uint8)
        im[f[..., 0] > 0], im[f[..., 1] > 0] = (255, 60, 60), (60, 60, 255)
        Image.fromarray(im).resize((hw[1] * 4, hw[0] * 4), Image.NEAREST).save(out / f"dvs_{name}.png")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--demo", type=Path)
    ap.add_argument("--dvs", type=Path)
    a = ap.parse_args(argv)
    if a.demo:
        make_demo(a.demo)
    if a.dvs:
        make_dvs_samples(a.dvs)
    if a.frame:
        if not a.out:
            ap.error("--frame needs --out")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(compose_sheet(load_frame(a.frame))[0]).save(a.out)
    if not (a.frame or a.demo or a.dvs):
        ap.error("give --frame, --demo or --dvs")


if __name__ == "__main__":
    main()
