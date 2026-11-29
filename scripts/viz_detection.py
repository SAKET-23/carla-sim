"""Bird's-eye-view renders of LiDAR points, ground-truth boxes (green) and predictions (orange, with score).

viz_detection.py --pred PRED_DIR --labels DATA/labels --points DATA/points --ids 000010 000020 --out OUT
--ids may be 'all' (every prediction file). --labels/--points may also be the dataset root.
Writes OUT/frames/%06d.jpg (in --ids order) and OUT/montage.jpg (2x2 of the first four).
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE, RANGE_M = 1000, 50.0
GREEN, ORANGE = (60, 220, 90), (255, 140, 0)


def read_boxes(path: Path) -> list[tuple]:
    """(x, y, length, width, yaw, name, score or None) per line; label files have 8 columns, preds 9."""
    out = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f:
            x, y, _, ln, w, _, yaw = map(float, f[:7])
            out.append((x, y, ln, w, yaw, f[7], float(f[8]) if len(f) > 8 else None))
    return out


def _px(x: float, y: float) -> tuple[float, float]:
    s = SIZE / (2 * RANGE_M)  # ego +x is up in the image, +y is left
    return SIZE / 2 - y * s, SIZE / 2 - x * s


def draw_frame(points: np.ndarray, gts: list, preds: list) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), (18, 18, 22))
    d = ImageDraw.Draw(img)
    for r in range(10, int(RANGE_M) + 1, 10):
        rp = r * SIZE / (2 * RANGE_M)
        d.ellipse([SIZE / 2 - rp, SIZE / 2 - rp, SIZE / 2 + rp, SIZE / 2 + rp], outline=(55, 55, 65))
        d.text((SIZE / 2 + 3, SIZE / 2 - r * SIZE / (2 * RANGE_M)), f"{r} m", fill=(110, 110, 120))
    for x, y in points[:, :2]:
        if abs(x) < RANGE_M and abs(y) < RANGE_M:
            u, v = _px(float(x), float(y))
            d.point((u, v), fill=(150, 150, 150))
    for boxes, col in ((gts, GREEN), (preds, ORANGE)):
        for x, y, ln, w, yaw, name, score in boxes:
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [(x + dx * c - dy * s, y + dx * s + dy * c)
                       for dx, dy in ((ln / 2, w / 2), (ln / 2, -w / 2), (-ln / 2, -w / 2), (-ln / 2, w / 2))]  # fmt: skip
            pts = [_px(*p) for p in corners]
            d.line(pts + [pts[0]], fill=col, width=2)
            if score is not None:
                d.text((pts[0][0] + 3, pts[0][1] - 11), f"{name} {score:.2f}", fill=col)
    ex, ey = _px(0, 0)
    d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(80, 160, 255))
    for i, (txt, col) in enumerate((("ground truth", GREEN), ("prediction (score)", ORANGE),
                                    ("LiDAR points", (150, 150, 150)), ("ego", (80, 160, 255)))):  # fmt: skip
        d.rectangle([12, 12 + 18 * i, 24, 24 + 18 * i], fill=col)
        d.text((32, 12 + 18 * i), txt, fill=(235, 235, 235))
    return img


def _dir(p: Path, sub: str) -> Path:
    return p / sub if (p / sub).is_dir() else p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--points", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    ids = sorted(p.stem for p in a.pred.glob("*.txt")) if a.ids == ["all"] else a.ids
    lab_dir, pts_dir = _dir(a.labels, "labels"), _dir(a.points, "points")
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for n, i in enumerate(ids):
        img = draw_frame(
            np.load(pts_dir / f"{i}.npy"), read_boxes(lab_dir / f"{i}.txt"), read_boxes(a.pred / f"{i}.txt")
        )
        img.save(a.out / "frames" / f"{n:06d}.jpg", quality=90)
        frames.append(img)
    half = SIZE // 2
    montage = Image.new("RGB", (SIZE, SIZE))
    for k, img in enumerate(frames[:4]):
        montage.paste(img.resize((half, half), Image.LANCZOS), ((k % 2) * half, (k // 2) * half))
    montage.save(a.out / "montage.jpg", quality=90)
    print(f"{len(ids)} frames -> {a.out}")


if __name__ == "__main__":
    main()
