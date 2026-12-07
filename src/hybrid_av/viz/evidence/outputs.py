"""Key-frame PNGs and time-series plots of an evidence pack (frames/ and plots/ of section 2)."""

from pathlib import Path

import numpy as np

from hybrid_av.viz.evidence.render import critical_tick, render_frame

PLOT_COLS = ("speed", "cross_track", "solve_ms", "ttc_closing", "nearest_obj_m", "ate", "driving_score")


def key_ticks(pack, ticks: list[int]) -> dict[str, int]:
    """start, critical (worst metric tick) and end, plus every infraction tick, snapped to rendered ticks."""
    snap = lambda k: min(ticks, key=lambda t: abs(t - k))
    out = {"start": ticks[0], "critical": snap(critical_tick(pack)), "end": ticks[-1]}
    if "infraction" in pack.columns:
        for k in np.flatnonzero(np.nan_to_num(pack.metric("infraction")) > 0)[:10]:
            out[f"infraction_{int(k):05d}"] = snap(int(k))
    return out


def write_keyframes(pack, layout: str, ticks: list[int], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, k in key_ticks(pack, ticks).items():
        paths.append(out / f"{layout}_{name}.png")
        render_frame(pack, layout, k)[0].save(paths[-1])
    return paths


def write_plots(pack, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    t, paths = pack.metric("sim_time"), []
    bars = pack.manifest["bars"]
    for c in PLOT_COLS:
        if c not in pack.columns or not np.isfinite(pack.metric(c)).any():
            continue
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, pack.metric(c))
        if c in bars:
            ax.axhline(
                bars[c]["value"] if isinstance(bars[c], dict) else bars[c],
                color="orange",
                ls="--",
                label="bar",
            )
            ax.legend()
        ax.set_xlabel("sim time (s)")
        ax.set_ylabel(c)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        paths.append(out / f"{c}.png")
        fig.savefig(paths[-1], dpi=100)
        plt.close(fig)
    return paths
