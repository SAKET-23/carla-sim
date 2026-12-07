"""Segmenter gap report (X5 A13): where a test split loses mIoU, from files that survive the pod volume.

seg_gap_report.py --per-frame per_frame_iou.csv --hist hist_train.json [--confusion JSON | --strips DIR] --out report.md
--confusion: an 8x8 matrix (rows ground truth, columns prediction; `train_segmenter.py --eval` writes it).
--strips: the [camera | prediction | ground truth] strips of viz_segmentation.py; the confusion is recovered from
their colour overlays (approximate: half-resolution panels, JPEG) and checked against DIR/../summary.json.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viz_segmentation import LEGEND_H, PALETTE, PANEL_W, TITLE_H, iou_from_conf

from hybrid_av.perception.classes import TRAIN_CLASSES

IGNORE_GREY = 8  # a ground-truth overlay this close to the camera pixel is an ignored (unpainted) pixel


def low_runs(csv_path: Path, thresh: float) -> tuple[list[list[tuple[str, float]]], int]:
    """Runs of adjacent CSV rows below `thresh` as (id, mIoU) lists, and the number of rows."""
    rows = [(r["id"], float(r["miou"])) for r in csv.DictReader(csv_path.open())]
    runs, cur = [], []
    for fid, m in rows:
        if m < thresh:
            cur.append((fid, m))
        elif cur:
            runs.append(cur)
            cur = []
    return runs + ([cur] if cur else []), len(rows)


def class_shares(hist: dict) -> dict[str, float]:
    """Share of each train class among non-ignored pixels (key 255 is the ignore id)."""
    n = {i: hist.get(str(i), 0) for i in range(len(TRAIN_CLASSES))}
    total = sum(n.values())
    return {TRAIN_CLASSES[i]: v / total for i, v in n.items()}


def top_confusions(conf: np.ndarray, n: int = 3) -> list[tuple[str, str, float]]:
    """Largest off-diagonal entries as (true, predicted, share of the true class's pixels)."""
    conf = np.asarray(conf, float)
    share = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    np.fill_diagonal(share, 0.0)
    order = np.argsort(-share, axis=None)[:n]
    return [
        (TRAIN_CLASSES[t], TRAIN_CLASSES[p], float(share[t, p]))
        for t, p in zip(*np.unravel_index(order, share.shape))
    ]


def confusion_from_strip(strip: np.ndarray) -> np.ndarray:
    """8x8 int64 (rows ground truth, columns prediction) from one viz_segmentation strip, un-mixing the 50 % overlay:
    colour = 2 * overlay - camera, nearest palette entry; ground-truth pixels within IGNORE_GREY of the camera are ignore."""
    body = strip[TITLE_H : strip.shape[0] - LEGEND_H].astype(np.float32)
    cam, ovp, ovg = (body[:, i * PANEL_W : (i + 1) * PANEL_W] for i in range(3))

    def ids(ov):
        d = ((2 * ov - cam)[..., None, :] - PALETTE.astype(np.float32)) ** 2
        return d.sum(-1).argmin(-1)

    keep = np.abs(ovg - cam).max(-1) > IGNORE_GREY
    k = len(TRAIN_CLASSES)
    return np.bincount(ids(ovg)[keep] * k + ids(ovp)[keep], minlength=k * k).reshape(k, k).astype(np.int64)


def confusion_from_strips(directory: Path) -> np.ndarray:
    from PIL import Image

    return sum(
        confusion_from_strip(np.array(Image.open(f).convert("RGB"))) for f in sorted(directory.glob("*.jpg"))
    )


def report(per_frame: Path, hist: Path, confusion=None, strips: Path | None = None) -> str:
    out = ["# Segmenter gap report", ""]
    runs, n = low_runs(per_frame, 0.4)
    low = sum(len(r) for r in runs)
    out += [f"## Frames below 0.4 mIoU: {low} of {n} ({len(runs)} runs of adjacent scored frames)", ""]
    out += ["| run | frames | min mIoU |", "|---|---|---|"]
    for r in sorted(runs, key=lambda r: min(m for _, m in r))[:5]:
        fid, m = min(r, key=lambda t: t[1])
        out.append(
            f"| {r[0][0]}-{r[-1][0]} | {len(r)} ({', '.join(i for i, _ in r[:6])}{', ...' if len(r) > 6 else ''}) | {m:.4f} at {fid} |"
        )
    shares = class_shares(json.loads(hist.read_text()))
    out += ["", "## Training pixel shares", "", "| class | share |", "|---|---|"]
    out += [f"| {c} | {100 * s:.2f} % |" for c, s in shares.items()]
    approx = confusion is None and strips is not None
    if approx:
        confusion = confusion_from_strips(strips)
    if confusion is not None:
        conf = np.asarray(confusion)
        label = "approximate confusion (from strips)" if approx else "confusion"
        out += ["", f"## Top confusions, {label}", ""]
        for t, p, s in top_confusions(conf, 3):
            out.append(f"- {t} -> {p}: {100 * s:.1f} % of {t} pixels")
        road = top_confusions(conf[:1], 1)[0] if conf[0].sum() else None
        if road:
            sm = conf[0, TRAIN_CLASSES.index("static_obstacle")] / conf[0].sum()
            verdict = "confirmed" if road[1] == "static_obstacle" else "refuted"
            claim = f"README claim (road predicted as static_obstacle under the rails): {verdict}; "
            claim += f"road -> static_obstacle is {100 * sm:.1f} % of road pixels, "
            claim += f"the largest road confusion is {road[1]} ({100 * road[2]:.1f} %)."
            out += ["", claim]
        summary = strips.parent / "summary.json" if approx else None
        if summary is not None and summary.exists():
            ref = json.loads(summary.read_text())["iou"]
            got = dict(zip(TRAIN_CLASSES, iou_from_conf(conf).tolist()))
            checked = [c for c in TRAIN_CLASSES if ref[c] > 0.1]
            ok = all(abs(got[c] - ref[c]) <= 0.05 for c in checked)
            out += ["", "| class | strips IoU | summary.json IoU |", "|---|---|---|"]
            out += [f"| {c} | {got[c]:.3f} | {ref[c]:.3f} |" for c in TRAIN_CLASSES]
            out += ["", f"Check: every class with IoU > 0.1 within 0.05 of summary.json: {'PASSED' if ok else 'FAILED'}"
                    + ("" if ok else "; the exact confusion waits for the regenerated test set (B4 Step 2).")]  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-frame", type=Path, required=True)
    ap.add_argument("--hist", type=Path, required=True)
    ap.add_argument("--confusion", type=Path, help="JSON with a 'confusion' key or a bare 8x8 matrix")
    ap.add_argument("--strips", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    conf = None
    if a.confusion:
        raw = json.loads(a.confusion.read_text())
        conf = np.array(raw["confusion"] if isinstance(raw, dict) else raw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report(a.per_frame, a.hist, conf, a.strips))
    print(a.out.read_text())


if __name__ == "__main__":
    main()
