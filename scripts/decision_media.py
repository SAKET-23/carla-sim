"""Media of one LiteSim episode for the decision experiments: trace, MP4, start/critical/end PNGs, signal plots."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_video


def save_media(
    trace: dict, out: Path, critical: int, outcome: dict, signals: dict[str, tuple[np.ndarray, str]]
) -> None:
    """`signals`: panel title -> (values per tick, unit). `critical`: trace row of the critical moment."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "trace.npz", **trace)
    (out / "metrics.json").write_text(json.dumps({"infractions": outcome}))
    make_video.main(["--litesim", str(out / "trace.npz"), "--out", str(out / "video.mp4")])
    tr = make_video.with_final_row(trace)
    n = len(tr["t"])
    for name, i in (("start", 0), ("critical", min(critical, n - 1)), ("end", n - 1)):
        make_video.render_litesim_frame(tr, i).save(out / f"{name}.png")
    fig, axs = plt.subplots(len(signals), 1, figsize=(8, 2.2 * len(signals)), sharex=True)
    for ax, (title, (v, unit)) in zip(np.atleast_1d(axs), signals.items()):
        ax.plot(trace["t"][: len(v)], v)
        ax.axvline(trace["t"][min(critical, len(trace["t"]) - 1)], color="r", ls=":")
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=9)
    np.atleast_1d(axs)[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(out / "plots.png", dpi=110)
    plt.close(fig)
