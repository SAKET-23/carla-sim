"""Training-curve PNGs from the PIDNet and OpenPCDet logs.

plot_training.py --pidnet train_pidnet.log --pointpillars train_pointpillars.log --out DIR
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

_PID = re.compile(r"epoch (\d+)/\d+ loss ([\d.]+)")
_VAL = re.compile(r"val (?:epoch (\d+) )?m?iou ([\d.]+)", re.IGNORECASE)
_PCD = re.compile(r"Train:\s+(\d+)/\d+ .*?Loss: ([\d.]+) \(.*?LR: ([\d.e+-]+)")


def parse_pidnet(text: str) -> tuple[dict[int, float], dict[int, float]]:
    """(epoch -> loss, epoch -> val mIoU). Old logs print 'val mIoU X' after its epoch line."""
    loss, val, last = {}, {}, 0
    for line in text.splitlines():
        if m := _PID.search(line):
            last = int(m[1])
            loss[last] = float(m[2])
        elif m := _VAL.search(line):
            val[int(m[1]) if m[1] else last] = float(m[2])
    return loss, val


def parse_pcdet(text: str) -> tuple[dict[int, float], dict[int, float]]:
    """(epoch -> mean logged loss, epoch -> mean logged LR)."""
    ls, lr = defaultdict(list), defaultdict(list)
    for line in text.splitlines():
        if m := _PCD.search(line):
            ls[int(m[1])].append(float(m[2]))
            lr[int(m[1])].append(float(m[3]))
    mean = lambda d: {e: sum(v) / len(v) for e, v in sorted(d.items())}
    return mean(ls), mean(lr)


def _style(ax):
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def plot(title: str, loss: dict, lr: dict | None, path: Path, val: dict | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(7, 5), sharex=True, height_ratios=(3, 1), layout="constrained"
    )
    a1.plot(list(loss), list(loss.values()), lw=1.2, color="#2a6fdb", label="train loss")
    if val:
        a1.plot(list(val), list(val.values()), lw=1.2, color="#d9822b", marker="o", ms=3, label="val mIoU")
        a1.legend(frameon=False)
    a1.set_ylabel("loss")
    a1.set_title(title, loc="left")
    if lr:
        a2.plot(list(lr), list(lr.values()), lw=1.0, color="#555")
        a2.set_ylabel("LR")
    else:
        a2.set_visible(False)
    a2.set_xlabel("epoch")
    for ax in (a1, a2):
        _style(ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pidnet", type=Path)
    ap.add_argument("--pointpillars", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.pidnet:
        loss, val = parse_pidnet(a.pidnet.read_text(errors="replace"))
        plot("PIDNet-S training loss", loss, None, a.out / "pidnet_loss.png", val)
    if a.pointpillars:
        loss, lr = parse_pcdet(a.pointpillars.read_text(errors="replace"))
        plot("PointPillars training loss", loss, lr, a.out / "pointpillars_loss.png")


if __name__ == "__main__":
    main()
