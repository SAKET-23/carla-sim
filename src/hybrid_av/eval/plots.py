"""One-PNG episode summary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hybrid_av.eval.runner import EpisodeResult
from hybrid_av.planning.route import Route


def plot_episode(result: EpisodeResult, route: Route, out: Path) -> None:
    tr = result.trace
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(route.x, route.y, "k--", label="route")
    ax[0, 0].plot(tr["x"], tr["y"], label="ego")
    ax[0, 0].set(title="trajectory", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ax[0, 1].plot(tr["t"], tr["vx"], label="vx")
    ax[0, 1].plot(tr["t"], tr["alpha_v"] * route.speed_limit[0], label="alpha_v * limit (route start)")
    ax[0, 1].set(title="speed", xlabel="t [s]", ylabel="m/s")
    ax[1, 0].plot(tr["t"], tr["delta"])
    ax[1, 0].set(title="commanded steering", xlabel="t [s]", ylabel="rad")
    ax[1, 1].plot(tr["t"], tr["mu_est"], label="mu_est")
    ax[1, 1].plot(tr["t"], tr["mu_true"], label="mu_true")
    ax[1, 1].set(title="friction", xlabel="t [s]")
    for a in ax.flat:
        if a.get_legend_handles_labels()[0]:
            a.legend()
    fig.suptitle(f"{result.scenario} seed {result.seed}: DS {result.driving_score:.1f}")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


# ---- benchmark plots (Plan/07-evaluation/benchmark-matrix.md section 8) ----
# Layout read from a bench dir: rows.csv, traces/<method>__<family>__<seed>.npz, policies/<M>.pt.
import csv

import numpy as np
import torch

from hybrid_av.features.spec import FEATURE_NAMES, I_TARGET_CURVATURE, denormalize
from hybrid_av.policy.io import load_policy

G = 9.81
_I_GAP = FEATURE_NAMES.index("intersection_gap")
WET_METHODS = ("M0", "M1", "M3", "M6a")
SHORT = {"wet_curve": "wet", "merge_deadlock": "merge"}


def _m(m, fam):
    """Method name as run on an OOD family: M0-M2 are shared, M3-M6b are per family (M3_wet, M6a_merge)."""
    return m if m in ("M0", "M1", "M2") else f"{m}_{SHORT[fam]}"


def load_rows(bench: Path) -> list[dict]:
    with open(Path(bench) / "rows.csv", newline="") as f:
        return [
            {k: (v if k in ("method", "family", "route_set") else float(v)) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def load_traces(bench: Path) -> dict[tuple[str, str, int], dict[str, np.ndarray]]:
    out = {}
    for p in sorted((Path(bench) / "traces").glob("*.npz")):
        m, fam, seed = p.stem.split("__")
        with np.load(p) as z:
            out[(m, fam, int(seed))] = {k: z[k] for k in z.files}
    return out


def _group(traces, family, methods):
    return {
        m: [t for (mm, f, _), t in traces.items() if mm == _m(m, family) and f == family] for m in methods
    }


def _band(ax, group, key_fn, label_fn=None, grid_n=200):
    """Median and IQR over seeds of key_fn(trace) against route arc length, per method."""
    for m, trs in group.items():
        if not trs:
            continue
        top = max(t["route_s"].max() for t in trs)
        grid = np.linspace(0, top, grid_n)
        ys = np.array(
            [np.interp(grid, np.maximum.accumulate(t["route_s"]), key_fn(t), right=np.nan) for t in trs]
        )
        q1, med, q3 = np.nanpercentile(ys, [25, 50, 75], axis=0)
        ax.plot(grid, med, label=m)
        ax.fill_between(grid, q1, q3, alpha=0.2)
    ax.set_xlabel("route s [m]")
    ax.legend()


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def plot_wet_speed(traces, out, methods=WET_METHODS):
    fig, ax = plt.subplots(figsize=(8, 4))
    g = _group(traces, "wet_curve", methods)
    _band(ax, g, lambda t: t["vx"])
    ref = next((t for trs in g.values() for t in trs), None)
    if ref is not None:
        mu = ref["mu_true"]
        wet = mu < mu.max() - 1e-6
        if wet.any():
            ax.axvspan(
                ref["route_s"][wet].min(),
                ref["route_s"][wet].max(),
                color="C9",
                alpha=0.15,
                label="low-mu zone",
            )
        kappa = np.abs(denormalize(ref["z"])[:, I_TARGET_CURVATURE])
        ok = kappa > 1e-3
        ax.plot(ref["route_s"][ok], np.sqrt(mu[ok] * G / kappa[ok]), "k:", label="sqrt(mu g R)")
        ax.legend()
    ax.set(ylabel="vx [m/s]", title="wet curve: speed")
    return _save(fig, out)


def plot_wet_lat_ratio(traces, out, methods=WET_METHODS):
    fig, ax = plt.subplots(figsize=(8, 4))
    _band(ax, _group(traces, "wet_curve", methods), lambda t: np.abs(t["vx"] * t["r"]) / (t["mu_true"] * G))
    ax.axhline(1.0, color="k", ls="--")
    ax.set(ylabel="|vx r| / (mu g)", title="wet curve: lateral acceleration ratio")
    return _save(fig, out)


def plot_merge_survival(rows, out, methods=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in methods or dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == m and r["family"] == "merge_deadlock" and not r["crashed"]]
        if not sel:
            continue
        t = np.sort([r["duration"] for r in sel if r["complete"]])
        ax.step(np.r_[0, t], np.arange(len(t) + 1) / len(sel), where="post", label=m)
    ax.set(xlabel="time [s]", ylabel="fraction completed", title="merge: cumulative completion")
    ax.legend()
    return _save(fig, out)


def _commit_gap(t):
    """Intersection gap [s] at the commit: the first step above 1 m/s after the speed minimum (the yield).

    The minimum is taken only after the car first exceeds 1 m/s, so a standstill start is not the yield."""
    moving = np.nonzero(t["vx"] > 1.0)[0]
    s0 = int(moving[0]) if len(moving) else 0
    i = s0 + int(np.argmin(t["vx"][s0:]))
    go = np.nonzero(t["vx"][i:] >= 1.0)[0]
    return float(denormalize(t["z"])[i + (go[0] if len(go) else 0), _I_GAP])


def plot_merge_gap_hist(traces, out, methods=WET_METHODS):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, trs in _group(traces, "merge_deadlock", methods).items():
        if trs:
            ax.hist([_commit_gap(t) for t in trs], bins=10, alpha=0.5, label=m)
    ax.set(xlabel="intersection gap at commit [s]", ylabel="episodes", title="merge: accepted gap")
    ax.legend()
    return _save(fig, out)


RETENTION_METHODS = tuple(_m(m, f) for m in ("M3", "M4", "M5", "M6a") for f in SHORT)


def plot_retention_strip(rows, out, base="M0", methods=RETENTION_METHODS):
    from hybrid_av.eval.benchmark import _bootstrap_ci

    nom = {
        (r["method"], r["seed"]): r["driving_score"]
        for r in rows
        if r["family"] == "nominal" and not r["crashed"]
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(methods):
        d = np.array([v - nom[(base, s)] for (mm, s), v in nom.items() if mm == m and (base, s) in nom])
        if not len(d):
            continue
        ax.scatter(
            np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d, s=10, alpha=0.5
        )
        lo, hi = _bootstrap_ci(d)
        ax.errorbar(i, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], color="k", capsize=4)
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(-5, color="r", ls="--", lw=0.5)
    ax.set_xticks(range(len(methods)), methods)
    ax.set(ylabel=f"paired DS difference vs {base}", title="retention (nominal)")
    return _save(fig, out)


def plot_weight_heatmaps(base, edited: dict, out):
    names = ("fc1", "fc2", "fc3")
    fig, axs = plt.subplots(len(names), len(edited), figsize=(5 * len(edited), 7), squeeze=False)
    for j, (label, pol) in enumerate(edited.items()):
        for i, n in enumerate(names):
            d = (getattr(pol, n).weight - getattr(base, n).weight).detach().numpy()
            v = max(float(np.abs(d).max()), 1e-9)
            axs[i, j].imshow(d, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
            axs[i, j].set_title(f"{label} {n} dW")
    return _save(fig, out)


def _states(traces, ood):
    zs = [t["z"] for (_, f, _), t in traces.items() if (f != "nominal") == ood]
    return torch.as_tensor(np.concatenate(zs), dtype=torch.float32) if zs else None


def plot_activation_change(base, edited, traces, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for ood, label in ((True, "OOD states"), (False, "nominal states")):
        z = _states(traces, ood)
        if z is None:
            continue
        with torch.no_grad():
            a, b = base.forward_with_activations(z)[1], edited.forward_with_activations(z)[1]
        for ax, h in zip(axs, ("h1", "h2")):
            ax.plot((a[h] - b[h]).abs().mean(0).numpy(), label=label)
            ax.set(xlabel="neuron", ylabel=f"mean |d{h}|", title=h)
    axs[0].legend()
    return _save(fig, out)


def plot_attribution_shift(base, edited, traces, out):
    z0 = _states(traces, True)
    fig, axs = plt.subplots(2, 1, figsize=(10, 6))
    for ax, (k, name) in zip(axs, ((0, "alpha_v"), (2, "brake"))):
        for j, (label, pol) in enumerate((("base", base), ("edited", edited))):
            z = z0.clone().requires_grad_(True)
            pol(z)[:, k].sum().backward()
            ax.bar(np.arange(24) + 0.4 * j, (z.grad * z).abs().mean(0).detach().numpy(), 0.4, label=label)
        ax.set_xticks(np.arange(24), FEATURE_NAMES, rotation=70, fontsize=6)
        ax.set(title=f"|grad x input| for {name} on OOD states")
        ax.legend()
    return _save(fig, out)


def plot_solve_time_hist(traces, out, methods=WET_METHODS):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in methods:
        s = [t["solve_ms"][t["mpc_status"] != 4] for (mm, _, _), t in traces.items() if mm in {_m(m, f) for f in SHORT}]
        if s:
            ax.hist(np.concatenate(s), bins=40, alpha=0.5, label=m)
    ax.axvline(20, color="r", ls="--")
    ax.set(xlabel="MPC solve time [ms]", ylabel="steps", title="C4 solve time")
    ax.legend()
    return _save(fig, out)


def plot_trajectory_overlays(traces, out, methods=WET_METHODS, n_seeds=3):
    fams = ("wet_curve", "merge_deadlock")
    fig, axs = plt.subplots(len(fams), n_seeds, figsize=(4 * n_seeds, 3.5 * len(fams)), squeeze=False)
    for i, fam in enumerate(fams):
        seeds = sorted({s for (_, f, s) in traces if f == fam})[:n_seeds]
        for j, s in enumerate(seeds):
            for m in methods:
                if (_m(m, fam), fam, s) in traces:
                    axs[i, j].plot(
                        traces[(_m(m, fam), fam, s)]["x"], traces[(_m(m, fam), fam, s)]["y"], label=_m(m, fam)
                    )
            axs[i, j].set(title=f"{fam} seed {s}", aspect="equal")
        axs[i, 0].legend()
    return _save(fig, out)


def render_all(bench: Path, out_dir: Path) -> list[Path]:
    """Plots 1-10 into `out_dir` (plot 9's perception latency CDF comes from B8); 6-8 need policies/M0.pt and M3_wet.pt (or M3_merge.pt)."""
    bench, out = Path(bench), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, traces = load_rows(bench), load_traces(bench)
    pol = {}
    for k, names in (("M0", ("M0",)), ("M3", ("M3_wet", "M3_merge")), ("M5", ("M5_wet", "M5_merge"))):
        if p := next((p for n in names if (p := bench / "policies" / f"{n}.pt").is_file()), None):
            pol[k] = load_policy(p)[0]
    made = [
        plot_wet_speed(traces, out / "p01_wet_speed.png"),
        plot_wet_lat_ratio(traces, out / "p02_wet_lat_ratio.png"),
        plot_merge_survival(rows, out / "p03_merge_survival.png"),
        plot_merge_gap_hist(traces, out / "p04_merge_gap_hist.png"),
        plot_retention_strip(rows, out / "p05_retention_strip.png"),
    ]
    if "M0" in pol and "M3" in pol:
        edited = {k: v for k, v in pol.items() if k != "M0"}
        made += [
            plot_weight_heatmaps(pol["M0"], edited, out / "p06_weight_heatmaps.png"),
            plot_activation_change(pol["M0"], pol["M3"], traces, out / "p07_activation_change.png"),
            plot_attribution_shift(pol["M0"], pol["M3"], traces, out / "p08_attribution_shift.png"),
        ]
    return made + [
        plot_solve_time_hist(traces, out / "p09_solve_time_hist.png"),
        plot_trajectory_overlays(traces, out / "p10_trajectory_overlays.png"),
    ]
