"""Render [camera | prediction | ground truth] strips for the segmentation model (pod or CPU).

viz_segmentation.py --config configs/perception/segmentation.yaml --checkpoint seg.pth --data DIR \
    --split test --ids all --stride 1 --out OUT [--device cuda]
Writes OUT/frames/%06d.jpg (sequential, ffmpeg-ready), per_frame_iou.csv, summary.json, best/median/worst.jpg.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from hybrid_av.perception.classes import IGNORE_ID, TRAIN_CLASSES

PALETTE = np.array(
    [(128, 64, 128), (244, 35, 232), (0, 0, 142), (220, 20, 60), (190, 153, 153), (107, 142, 35),
     (70, 130, 180), (150, 150, 150)], np.uint8,
)  # fmt: skip
PANEL_W, TITLE_H, LEGEND_H = 640, 22, 26


def split_ids(root: Path, split: str) -> list[str]:
    f = root / "ImageSets" / f"{split}.txt"
    return f.read_text().split() if f.exists() else sorted(p.stem for p in (root / "images").glob("*.png"))


def confusion(lab: np.ndarray, pred: np.ndarray) -> np.ndarray:
    k, m = len(TRAIN_CLASSES), lab != IGNORE_ID
    return np.bincount(lab[m].astype(int) * k + pred[m], minlength=k * k).reshape(k, k)


def iou_from_conf(conf: np.ndarray) -> np.ndarray:
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    return np.where(union > 0, np.diag(conf) / np.maximum(union, 1), np.nan)


def overlay(rgb: np.ndarray, ids: np.ndarray) -> np.ndarray:
    col, valid = PALETTE[np.minimum(ids, len(PALETTE) - 1)], (ids != IGNORE_ID)[..., None]
    return np.where(valid, (0.5 * rgb + 0.5 * col).astype(np.uint8), rgb)


def strip(rgb: np.ndarray, pred: np.ndarray, lab: np.ndarray) -> Image.Image:
    h = round(rgb.shape[0] * PANEL_W / rgb.shape[1])
    panels = [rgb, overlay(rgb, pred), overlay(rgb, lab)]
    out = Image.new("RGB", (3 * PANEL_W, TITLE_H + h + LEGEND_H), (20, 20, 20))
    d = ImageDraw.Draw(out)
    for i, (title, p) in enumerate(zip(("Camera", "PIDNet-S prediction", "Ground truth"), panels)):
        out.paste(Image.fromarray(p).resize((PANEL_W, h), Image.BILINEAR), (i * PANEL_W, TITLE_H))
        d.text((i * PANEL_W + 6, 5), title, fill=(255, 255, 255))
    x = 8
    for name, c in zip(TRAIN_CLASSES, PALETTE):
        d.rectangle([x, TITLE_H + h + 7, x + 12, TITLE_H + h + 19], fill=tuple(int(v) for v in c))
        d.text((x + 17, TITLE_H + h + 8), name, fill=(255, 255, 255))
        x += 17 + 8 * len(name) + 22
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids", default="all", help="N (first N after striding) or 'all'")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    from hybrid_av.perception.segmentation_torch import build

    cfg = yaml.safe_load(a.config.read_text())
    cfg.update(weights=str(a.checkpoint), device=a.device, name="pidnet_s")
    seg = build(cfg)
    ids = split_ids(a.data, a.split)[:: a.stride]
    ids = ids if a.ids == "all" else ids[: int(a.ids)]
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    total, rows = np.zeros((len(TRAIN_CLASSES),) * 2, np.int64), []
    for n, i in enumerate(ids):
        rgb = np.array(Image.open(a.data / "images" / f"{i}.png").convert("RGB"))
        lab = np.array(Image.open(a.data / "labels" / f"{i}.png"))
        pred = seg(rgb)
        conf = confusion(lab, pred)
        total += conf
        rows.append((i, float(np.nanmean(iou_from_conf(conf)))))
        strip(rgb, pred, lab).save(a.out / "frames" / f"{n:06d}.jpg", quality=90)
    (a.out / "per_frame_iou.csv").write_text("id,miou\n" + "".join(f"{i},{m:.4f}\n" for i, m in rows))
    iou = iou_from_conf(total)
    (a.out / "summary.json").write_text(
        json.dumps(
            {
                "frames": len(ids),
                "iou": dict(zip(TRAIN_CLASSES, iou.tolist())),
                "miou": float(np.nanmean(iou)),
            },
            indent=1,
        )
    )
    order = sorted(range(len(rows)), key=lambda n: rows[n][1])
    for name, n in (("worst", order[0]), ("median", order[len(order) // 2]), ("best", order[-1])):
        (a.out / f"{name}.jpg").write_bytes((a.out / "frames" / f"{n:06d}.jpg").read_bytes())
    print(f"{len(ids)} frames -> {a.out}")


if __name__ == "__main__":
    main()
