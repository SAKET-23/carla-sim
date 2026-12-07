"""Write day.png, night.png and fog.png (640x360) rendered from a synthetic scene with the thermal proxy.

thermal_samples.py --out DIR. Every image carries the caption "synthetic proxy".
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hybrid_av.config import load_dataclass
from hybrid_av.sensors.thermal import ThermalConfig, render_lwir, temperature_image

ROOT = Path(__file__).resolve().parents[1]
SKY, ROAD, CAR, PED = 11, 1, 14, 12  # CARLA semantic tags


def scene(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    tag = np.full((h, w), ROAD, np.uint8)
    tag[: h // 3] = SKY
    inst = np.zeros((h, w), np.uint16)
    tag[170:260, 360:520], inst[170:260, 360:520] = CAR, 1
    tag[160:280, 160:200], inst[160:280, 160:200] = PED, 2
    return tag, inst


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/sensors/thermal.yaml")
    a = ap.parse_args(argv)
    cfg = load_dataclass(ThermalConfig, a.config)
    tag, inst = scene(*cfg.size)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, sun, fog in (("day", 70.0, 0.0), ("night", -20.0, 0.0), ("fog", -20.0, 1.0)):
        img = render_lwir(
            temperature_image(tag, inst, {1: 8.0}, sun, cfg), fog, cfg, np.random.default_rng(0)
        )
        im = Image.fromarray((img >> 8).astype(np.uint8)).convert("RGB")
        ImageDraw.Draw(im).text((6, 4), f"synthetic proxy ({name})", fill=(255, 255, 0))
        im.save(a.out / f"{name}.png")


if __name__ == "__main__":
    main()
