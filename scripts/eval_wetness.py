"""Offline evaluation of the road-wetness cue (perception/wetness.py).

eval_wetness.py frames --frames DIR --labels wet|dry --seg pidnet|gt-semantic [--out cues.json] [--other cues.json]
    DIR holds rgb *.png/*.jpg; gt-semantic reads DIR/semantic/<same name>.png (CARLA tag in channel 0).
    Writes the per-frame cues; with --other (the cues of the other label) also prints the wet-vs-dry AUC.
eval_wetness.py warning --runs DIR [--cue-const C] [--threshold 0.5] [--plot-dir DIR]
    DIR holds trace .npz files. The cue series is the trace's `wetness` array, or the constant C (LiteSim has no
    camera). Per episode: warning_s = t(mu_est < 0.7) - t(cue >= threshold for 5 consecutive frames) against the
    recorded mu_est, and false_alarm_frac. The friction estimator is replayed with the cue to give mu_cue.
"""

import argparse
import json
from pathlib import Path

import numpy as np

MU_DROP = 0.7
N_CONSEC = 5


def first_time(t: np.ndarray, hit: np.ndarray) -> float:
    return float(t[np.argmax(hit)]) if hit.any() else float("nan")


def warning_metrics(t, cue, mu_est, threshold: float = 0.5) -> dict:
    on = cue >= threshold
    run = np.array([on[i : i + N_CONSEC].all() and i + N_CONSEC <= len(on) for i in range(len(on))])
    return {
        "warning_s": first_time(t, mu_est < MU_DROP) - first_time(t, run),
        "false_alarm_frac": float(on.mean()),
    }


def replay_mu(tr, cue) -> np.ndarray:
    """mu_est of the recorded ego states with the cue fed to the estimator (dt 0.05, one-tick-old steering)."""
    from hybrid_av.features.friction import FrictionEstimator
    from hybrid_av.types import EgoState
    from hybrid_av.vehicle.params import VehicleParams

    est, out = FrictionEstimator(VehicleParams()), []
    delta = np.concatenate([[0.0], tr["delta"][:-1]])
    for i in range(len(tr["t"])):
        ego = EgoState(*(float(tr[k][i]) for k in ("t", "x", "y", "psi", "vx", "vy", "r", "ax")))
        out.append(est.update(ego, float(delta[i]), 0.05, wetness=float(cue[i])))
    return np.array(out)


def auc(wet, dry) -> float:
    wet, dry = np.asarray(wet), np.asarray(dry)
    return float(((wet[:, None] > dry[None]) + 0.5 * (wet[:, None] == dry[None])).mean())


def plot_episode(tr, cue, mu_cue, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = tr["route_s"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a.plot(s, tr["mu_true"], "k", label="mu_true")
    a.plot(s, tr["mu_est"], label="mu_est (no cue)")
    a.plot(s, mu_cue, label="mu_est (with cue)")
    a.axhline(MU_DROP, color="grey", ls=":")
    a.plot(s, cue, "g--", lw=0.8, label="cue")
    a.legend(loc="lower left")
    a.set_title(title)
    b.plot(s, tr["vx"])
    b.set_ylabel("speed [m/s]")
    b.set_xlabel("route s [m]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_warning(a) -> None:
    rows = []
    for f in sorted(Path(a.runs).glob("*.npz")):
        tr = dict(np.load(f))
        n = len(tr["t"])
        cue = tr["wetness"] if "wetness" in tr else np.full(n, a.cue_const)
        mu_cue = replay_mu(tr, cue)
        m = warning_metrics(tr["t"], cue, tr["mu_est"], a.threshold)
        i0, i1 = np.argmax(tr["mu_est"] < MU_DROP), np.argmax(mu_cue < MU_DROP)
        hit0, hit1 = (tr["mu_est"] < MU_DROP).any(), (mu_cue < MU_DROP).any()
        m |= {
            "run": f.stem,
            "earlier_s": float(tr["t"][i0] - tr["t"][i1]) if hit0 and hit1 else float("nan"),
            "earlier_m": float(tr["route_s"][i0] - tr["route_s"][i1]) if hit0 and hit1 else float("nan"),
            "mu_drop_s_cue": float(tr["t"][i1]) if hit1 else float("nan"),
            "mu_drop_s_base": float(tr["t"][i0]) if hit0 else float("nan"),
        }
        rows.append(m)
        if a.plot_dir:
            Path(a.plot_dir).mkdir(parents=True, exist_ok=True)
            plot_episode(tr, cue, mu_cue, Path(a.plot_dir) / f"{f.stem}.png", f.stem)
    print(json.dumps(rows, indent=1))


def cmd_frames(a) -> None:
    from PIL import Image

    from hybrid_av.perception.wetness import road_wetness

    if a.seg == "gt-semantic":
        from hybrid_av.perception.base import GtSegmenter

        seg = GtSegmenter()
    else:
        import yaml

        from hybrid_av.perception.segmentation_torch import build

        seg = build(yaml.safe_load(Path("configs/perception/segmentation.yaml").read_text()))
    cues = []
    for f in sorted([*Path(a.frames).glob("*.png"), *Path(a.frames).glob("*.jpg")]):
        rgb = np.asarray(Image.open(f).convert("RGB"))
        src = (
            np.asarray(Image.open(Path(a.frames) / "semantic" / (f.stem + ".png")))
            if a.seg == "gt-semantic"
            else rgb
        )
        c = road_wetness(rgb, seg(src) == 0)
        if c is not None:
            cues.append(c)
    out = {"label": a.labels, "cues": cues}
    if a.out:
        Path(a.out).write_text(json.dumps(out))
    if a.other:
        o = json.loads(Path(a.other).read_text())
        wet, dry = (cues, o["cues"]) if a.labels == "wet" else (o["cues"], cues)
        out["auc"] = auc(wet, dry)
    print(json.dumps({k: v for k, v in out.items() if k != "cues"} | {"n": len(cues)}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--frames", type=Path, required=True)
    f.add_argument("--labels", choices=["wet", "dry"], required=True)
    f.add_argument("--seg", choices=["pidnet", "gt-semantic"], required=True)
    f.add_argument("--out", type=Path)
    f.add_argument("--other", type=Path)
    w = sub.add_parser("warning")
    w.add_argument("--runs", type=Path, required=True)
    w.add_argument("--cue-const", type=float, default=1.0)
    w.add_argument("--threshold", type=float, default=0.5)
    w.add_argument("--plot-dir", type=Path)
    a = ap.parse_args()
    (cmd_frames if a.cmd == "frames" else cmd_warning)(a)


if __name__ == "__main__":
    main()
