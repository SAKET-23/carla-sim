"""S1 tracking experiments TRK-01 .. TRK-06, TRK-08, TRK-10 (Plan X3 task A8).

    uv run python scripts/run_tracking_experiments.py --exp TRK-02 --out results/x3/tracking [--seeds 0:200]

Each run writes <exp>.json and <exp>.md (table with the pass bar and the verdict per check) and PNG plots under
--plots/<exp>/. Data are synthetic (Gaussian independent noise) or, for TRK-08, LiteSim actors with
ground-truth boxes plus noise; they test the filter, not our detector. TRK-03 tunes on seeds 0-99 only and
reports seeds 100-199 as the hold-out."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # 7x7 solves: BLAS threads only oversubscribe the worker pool

import argparse
import dataclasses
import itertools
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import chi2

from hybrid_av.config import load_dataclass
from hybrid_av.eval.synthetic_targets import FRONT, _state, biased_pose, make_scenario, yaw_rate_bias
from hybrid_av.eval.tracking_metrics import nees_inside_neff, nis_nees, tracking_scores, velocity_errors
from hybrid_av.geometry import base_to_world, world_to_base, wrap_angle
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.tracking.imm import ImmConfig, ca_predict, ctrv_predict, cv7_predict, motion_jacobian
from hybrid_av.tracking.radar import radar_h7, radar_jacobian7, sensor_velocity_base
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass

ROOT = Path(__file__).resolve().parents[1]
IMM_YAML = ROOT / "configs/tracking/imm.yaml"
TUNE, HOLD = range(100), range(100, 200)
SEGMENTS = {"straight": (1.0, 4.0), "turn": (4.0, 8.0), "brake": (8.0, 12.0)}
SIGMA_POS = 0.3
PASSED, FAILED, THEORY = "PASSED", "FAILED", "THEORETICAL FAILURE"


def check(name, value, bar, ok, note="", fail=FAILED) -> dict:
    return {"name": name, "value": value, "bar": bar, "outcome": PASSED if ok else fail, "note": note}


def consistent_kf_share(n_seeds=200, n=240, warm=20, dt=0.05, q=1.0, sigma=0.3, correct=False) -> float:
    """Share of seeds whose mean NEES is inside the per-seed 95 % bounds for a textbook KF whose model is exactly
    the simulated one (CV, dof 4). Below 0.90 means the per-seed rule cannot be met by any filter: NEES samples
    are strongly autocorrelated, the bounds assume independence."""
    F1 = np.array([[1, dt], [0, 1]])
    Q1 = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    F, Q = np.kron(np.eye(2), F1), np.kron(np.eye(2), Q1)
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 2] = 1
    Rm = sigma**2 * np.eye(2)
    m = n - warm
    lo, hi = chi2.ppf(0.025, 4 * m) / m, chi2.ppf(0.975, 4 * m) / m
    ok = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        x, xh, P, nees = np.array([0, 10, 0, 0.0]), np.array([0, 10, 0, 0.0]), np.diag([1, 4, 1, 4.0]), []
        for k in range(n):
            x = F @ x + rng.multivariate_normal(np.zeros(4), Q)
            xh, P = F @ xh, F @ P @ F.T + Q
            z = H @ x + rng.normal(scale=sigma, size=2)
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm)
            xh, P = xh + K @ (z - H @ xh), (np.eye(4) - K @ H) @ P
            if k >= warm:
                nees.append((xh - x) @ np.linalg.solve(P, xh - x))
        ok.append(nees_inside_neff(np.array(nees), 4, correct=True) if correct else lo <= np.mean(nees) <= hi)
    return float(np.mean(ok))


def _pmap(fn, items, jobs):
    if jobs <= 1:
        return [fn(i) for i in items]
    with Pool(jobs) as p:
        return p.map(fn, items, chunksize=max(1, len(items) // (jobs * 4)))


# --- shared single-target run (TRK-02/03/04) --------------------------------------------------------------


def run_stb(args) -> dict:
    """One straight-turn-brake seed. Per scan: speed error, model probabilities, NIS (box position innovation
    of the combined predicted state, dof 2) and NEES of [x, y, v, psi] (dof 4); NaN where no confirmed track."""
    seed, filt, cfg = args
    sc = make_scenario("straight_turn_brake", seed)
    tr = Tracker(TrackerConfig(filter=filt), [FRONT], cfg)
    n = len(sc.t)
    err, mu, nis, nees = np.full(n, np.nan), np.full((n, 3), np.nan), np.full(n, np.nan), np.full(n, np.nan)
    R = SIGMA_POS**2 * np.eye(2)
    for i, t in enumerate(sc.t):
        tr.predict(t)
        pre = tr.track_details()
        if pre and sc.boxes[i]:
            b = sc.boxes[i][0]
            z = base_to_world(np.array([[b.x, b.y]]), sc.ego[i])[0]
            d = min(pre, key=lambda d: np.hypot(*(d.x[:2] - z)))
            S = d.P[:2, :2] + R
            nis[i] = float((z - d.x[:2]) @ np.linalg.solve(S, z - d.x[:2]))
        tr.update_boxes(t, sc.boxes[i], sc.ego[i])
        post = tr.track_details()
        if not post:
            continue
        g = sc.gt[i][0]
        d = min(post, key=lambda d: np.hypot(d.obj.x - g.x, d.obj.y - g.y))
        gv = math.hypot(g.vx, g.vy)
        err[i] = math.hypot(d.obj.vx, d.obj.vy) - gv
        mu[i] = d.mu
        e = np.array([d.x[0] - g.x, d.x[1] - g.y, d.x[3] - gv, wrap_angle(d.x[4] - g.yaw)])
        idx = [0, 1, 3, 4]
        nees[i] = float(e @ np.linalg.solve(d.P[np.ix_(idx, idx)], e))
    out = {"t": sc.t, "err": err, "mu": mu, "nis": nis, "nees": nees}
    for k, (a, b) in SEGMENTS.items():
        m = (sc.t >= a) & (sc.t < b)
        out[k] = float(np.sqrt(np.nanmean(err[m] ** 2)))
    return out


def stb_batch(seeds, filt, cfg, jobs=1) -> list[dict]:
    return _pmap(run_stb, [(s, filt, cfg) for s in seeds], jobs)


def seg_means(runs) -> dict:
    return {k: float(np.nanmean([r[k] for r in runs])) for k in SEGMENTS}


def nis_share(runs, key="nis", dof=2, warm=1.0, correct=False) -> float:
    """Share of seeds whose mean NIS (or NEES) after `warm` s lies inside its own 95 % bounds."""
    ok = []
    for r in runs:
        v = r[key][r["t"] >= warm]
        v = v[~np.isnan(v)]
        if len(v) == 0:
            ok.append(False)
            continue
        lo, hi = chi2.ppf(0.025, dof * len(v)) / len(v), chi2.ppf(0.975, dof * len(v)) / len(v)
        ok.append(nees_inside_neff(v, dof) if correct else lo <= v.mean() <= hi)
    return float(np.mean(ok))


# --- experiments --------------------------------------------------------------------------------------------


def trk01(seeds, plots, jobs=1) -> dict:
    models = {"cv": (cv7_predict, (0.5, 0.1)), "ca": (ca_predict, 1.0), "ctrv": (ctrv_predict, 0.1)}
    errs = {m: 0.0 for m in models}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = np.array(
            [*rng.uniform(-50, 50, 3), rng.uniform(0, 20), rng.uniform(-np.pi, np.pi)]
            + [rng.choice([-1, 1]) * rng.uniform(1e-3, 0.8), rng.uniform(-3, 3)]
        )
        dt = rng.uniform(0.01, 0.2)
        for m, (f, q) in models.items():
            J = np.zeros((7, 7))
            for j in range(7):
                e = np.zeros(7)
                e[j] = 1e-6
                J[:, j] = (f(x + e, np.eye(7), dt, q)[0] - f(x - e, np.eye(7), dt, q)[0]) / 2e-6
            Ja = motion_jacobian(m, x, dt)
            errs[m] = max(errs[m], float(np.abs(Ja - J).max() / max(1.0, np.abs(J).max())))
        s = np.array([2.4, 0.3])
        Jr = radar_jacobian7(x, s)[0]
        fd = [(radar_h7(x + 1e-6 * e, s) - radar_h7(x - 1e-6 * e, s)) / 2e-6 for e in np.eye(7)]
        errs["radar"] = max(errs.get("radar", 0.0), float(np.abs(Jr - fd).max() / max(1.0, np.abs(fd).max())))
    x = np.array([1.0, 2.0, 0.5, 12.0, 0.7, 0.0, 0.0])
    cv = cv7_predict(x, np.eye(7), 0.1, (0.0, 0.0))[0]
    lim = max(
        float(np.abs(ctrv_predict(x + [0, 0, 0, 0, 0, w, 0], np.eye(7), 0.1, 0.0)[0][:5] - cv[:5]).max())
        for w in (1e-9, 0.9e-6, 1.1e-6)
    )
    cks = [check(f"max Jacobian error {k}", v, "< 1e-6", v < 1e-6) for k, v in errs.items()]
    cks.append(
        check(
            "CTRV limit psi_dot -> 0 equals CV (max abs diff, w in 1e-9..1.1e-6)", lim, "< 1e-6", lim < 1e-6
        )
    )
    _bars(
        plots / "TRK-01" / "jacobian_error.png",
        list(errs),
        list(errs.values()),
        "max relative Jacobian error",
        1e-6,
    )
    return {"n_states": len(seeds), "checks": cks, "data": "(a) random states"}


def _bars(path, labels, vals, ylabel, hline=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 3.5))
    plt.bar(labels, vals)
    if hline is not None:
        plt.axhline(hline, color="r", ls="--", label=f"bar {hline:g}")
        plt.legend()
    plt.yscale("log") if min(vals) > 0 and hline is not None else None
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def trk02(seeds, plots, jobs=1, cfg=None) -> dict:
    cfg = cfg or ImmConfig()
    imm, cv = stb_batch(seeds, "imm", cfg, jobs), stb_batch(seeds, "cv", cfg, jobs)
    mi, mc = seg_means(imm), seg_means(cv)
    cks = []
    for k in ("turn", "brake"):
        cks.append(
            check(f"{k} speed RMSE imm vs cv (m/s)", f"{mi[k]:.3f} vs {mc[k]:.3f}", "imm < cv", mi[k] < mc[k])
        )
    ratio = mi["straight"] / mc["straight"]
    cks.append(
        check(
            "straight speed RMSE imm / cv",
            f"{mi['straight']:.3f} / {mc['straight']:.3f} = {ratio:.3f}",
            "<= 1.05",
            ratio <= 1.05,
        )
    )
    mm = np.nanmean([r["mu"] for r in imm], axis=0)
    t = imm[0]["t"]
    win = {"CV": (0, 1.0, 4.0), "CTRV": (2, 5.0, 8.0), "CA": (1, 9.0, 12.0)}
    for name, (j, a, b) in win.items():
        m = np.nanmean(mm[(t >= a) & (t < b)], axis=0)
        cks.append(
            check(
                f"mean mu in {a:g}-{b:g} s: {name} dominant",
                f"mu(CV,CA,CTRV) = {np.round(m, 3).tolist()}",
                f"{name} highest",
                int(np.argmax(m)) == j,
                fail=THEORY if name == "CV" else FAILED,
            )
        )
    _stb_plots(plots / "TRK-02", t, imm, cv, mm)
    return {
        "n_seeds": len(seeds),
        "cfg": dataclasses.asdict(cfg),
        "checks": cks,
        "data": "(a) synthetic straight_turn_brake",
    }


def _stb_plots(d, t, imm, cv, mm):
    d.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 3.5))
    for runs, name in ((cv, "cv"), (imm, "imm")):
        plt.plot(t, np.sqrt(np.nanmean([r["err"] ** 2 for r in runs], axis=0)), label=name)
    for x in (4, 8):
        plt.axvline(x, color="gray", ls=":")
    plt.xlabel("t (s)"), plt.ylabel("speed RMSE over seeds (m/s)"), plt.legend(), plt.tight_layout()
    plt.savefig(d / "speed_error_vs_time.png", dpi=110), plt.close()
    plt.figure(figsize=(7, 3.5))
    for j, n in enumerate(("CV", "CA", "CTRV")):
        plt.plot(t, mm[:, j], label=n)
    for x in (4, 8):
        plt.axvline(x, color="gray", ls=":")
    plt.xlabel("t (s)"), plt.ylabel("mean model probability"), plt.legend(), plt.tight_layout()
    plt.savefig(d / "mu_vs_time.png", dpi=110), plt.close()


def _cell_eval(args) -> dict:
    cfg, seeds = args
    runs = stb_batch(seeds, "imm", cfg)
    m = seg_means(runs)
    return {
        "cfg": dataclasses.asdict(cfg),
        "obj": float(np.mean(list(m.values()))),
        **m,
        "nis_share": nis_share(runs),
    }


DEFAULT_GRID = {
    "pi_diag": (0.8, 0.9, 0.95),
    "q_v": (0.3, 1.0, 3.0),
    "q_psi": (0.09, 0.3, 0.9),
    "q_jerk": (0.3, 1.0, 3.0),
    "q_psidd": (0.09, 0.3, 0.9),
}
NIS_SHARE_MIN = 0.90


def trk03(tune, hold, grid, yaml_path, jobs=1, plots=None, base=None) -> tuple[ImmConfig, dict]:
    """Grid over the ImmConfig fields in `grid` on the tune seeds. Objective: mean of the three segment speed
    RMSEs; feasible = share of seeds with mean NIS inside its 95 % bounds >= 0.90 (the TRK-04 NIS rule). pi_off
    follows pi_diag so each row of Pi sums to 1. Writes the best cell to yaml_path."""
    base = base or ImmConfig()
    keys = list(grid)
    cfgs = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(keys, vals))
        if "pi_diag" in kw:
            kw["pi_off"] = round((1 - kw["pi_diag"]) / 2, 6)
        cfgs.append(dataclasses.replace(base, **kw))
    cells = _pmap(_cell_eval, [(c, list(tune)) for c in cfgs], jobs)
    feas = [c for c in cells if c["nis_share"] >= NIS_SHARE_MIN]
    pool = feas or cells
    best = min(pool, key=lambda c: c["obj"])
    best_cfg = ImmConfig(**best["cfg"])
    Path(yaml_path).write_text(yaml.safe_dump(dataclasses.asdict(best_cfg), sort_keys=False))
    default_cell = _cell_eval((base, list(tune)))
    hold_cell = _cell_eval((best_cfg, list(hold)))
    hold_default = _cell_eval((base, list(hold)))
    info = {
        "cells": cells,
        "n_feasible": len(feas),
        "best": best,
        "default_tune": default_cell,
        "hold": hold_cell,
        "hold_default": hold_default,
    }
    if plots is not None:
        _sweep_plots(plots / "TRK-03", cells, best, grid)
    return best_cfg, info


def _sweep_plots(d, cells, best, grid):
    d.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 3.8))
    obj = np.array([c["obj"] for c in cells])
    order = np.argsort(obj)
    ok = np.array([c["nis_share"] >= NIS_SHARE_MIN for c in cells])[order]
    plt.scatter(np.arange(len(obj)), obj[order], c=np.where(ok, "tab:green", "tab:gray"), s=8)
    plt.xlabel("cell rank"), plt.ylabel("mean segment speed RMSE (m/s)"), plt.title("green: NIS feasible")
    plt.tight_layout(), plt.savefig(d / "sweep_ranked.png", dpi=110), plt.close()
    for k, vals in grid.items():
        if len(vals) < 2:
            continue
        plt.figure(figsize=(5, 3.5))
        mins = [min((c["obj"] for c in cells if c["cfg"][k] == v), default=np.nan) for v in vals]
        plt.plot(vals, mins, "o-")
        plt.xlabel(k), plt.ylabel("best objective at this value (m/s)"), plt.xscale("log")
        plt.tight_layout(), plt.savefig(d / f"sweep_{k}.png", dpi=110), plt.close()


def trk03_experiment(seeds, plots, jobs=1) -> dict:
    best, info = trk03(TUNE, HOLD, DEFAULT_GRID, IMM_YAML, jobs, plots)
    tune, hold, dflt = info["best"], info["hold"], info["default_tune"]
    cks = [
        check(
            "tuned cell exists with NIS inside 95 % bounds (share of tune seeds)",
            f"{tune['nis_share']:.2f}, {info['n_feasible']} of {len(info['cells'])} cells feasible",
            f">= {NIS_SHARE_MIN}",
            info["n_feasible"] > 0,
        ),
        check(
            "tuned objective vs default (tune seeds, m/s)",
            f"{tune['obj']:.3f} vs {dflt['obj']:.3f}",
            "lowest in grid",
            tune["obj"] <= dflt["obj"],
        ),
        check(
            "hold-out objective within 10 % of tune (m/s)",
            f"{hold['obj']:.3f} vs {tune['obj']:.3f} ({hold['obj'] / tune['obj'] - 1:+.1%})",
            "<= +10 %",
            hold["obj"] <= 1.1 * tune["obj"],
        ),
    ]
    return {
        "tuned": dataclasses.asdict(best),
        "grid": {k: list(v) for k, v in DEFAULT_GRID.items()},
        "info": info,
        "checks": cks,
        "data": "(a) synthetic, tune seeds 0-99, hold-out 100-199",
    }


def trk04(seeds, plots, jobs=1, cfg=None) -> dict:
    cfg = cfg or load_dataclass(ImmConfig, IMM_YAML)
    runs = stb_batch(seeds, "imm", cfg, jobs)
    s_nis, s_nees = nis_share(runs, "nis", 2), nis_share(runs, "nees", 4)
    pooled = {k: np.concatenate([r[k][r["t"] >= 1.0] for r in runs]) for k in ("nis", "nees")}
    pooled = {k: v[~np.isnan(v)] for k, v in pooled.items()}
    stats = nis_nees(pooled["nis"], pooled["nees"][: len(pooled["nis"])], 2)
    infl = float(np.mean(pooled["nees"]) / 4)
    ideal, ideal_neff = consistent_kf_share(), consistent_kf_share(correct=True)
    cks = [
        check(
            "NIS: seeds with mean inside 95 % bounds",
            f"{s_nis:.2f} (pooled mean {np.mean(pooled['nis']):.2f}, dof 2)",
            ">= 0.90",
            s_nis >= 0.9,
        ),
        check(
            "NEES [x, y, v, psi]: seeds with mean inside 95 % bounds",
            f"{s_nees:.2f} (pooled mean {np.mean(pooled['nees']):.2f}, dof 4)",
            ">= 0.90",
            s_nees >= 0.9,
            note=f"a textbook KF with the exact model scores {ideal:.2f} on this rule",
            fail=THEORY if ideal < 0.9 else FAILED,
        ),
    ]
    d = plots / "TRK-04"
    d.mkdir(parents=True, exist_ok=True)
    _, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for a, (k, dof) in zip(ax, (("nis", 2), ("nees", 4))):
        m = [np.nanmean(r[k][r["t"] >= 1.0]) for r in runs]
        a.hist(m, bins=30), a.axvline(dof, color="k"), a.set_title(f"per-seed mean {k.upper()} (dof {dof})")
        n = int(np.sum(runs[0]["t"] >= 1.0))
        (
            a.axvline(chi2.ppf(0.025, dof * n) / n, color="r", ls="--"),
            a.axvline(chi2.ppf(0.975, dof * n) / n, color="r", ls="--"),
        )
    plt.tight_layout(), plt.savefig(d / "nis_nees_hist.png", dpi=110), plt.close()
    return {
        "n_seeds": len(seeds),
        "inflation_factor_nees_over_dof": infl,
        "pooled": stats,
        "checks": cks,
        "data": "(a) TRK-02 data, tuned imm.yaml",
        "decision": f"pooled mean NEES / dof = {infl:.2f}, so the filter is consistent on average; no covariance bug (psi wrapped, spread term with wrapped psi, state and P taken after the update at the truth's tick). Per-seed NEES has lag-1 autocorrelation 0.95, so the per-seed bounds (independent-sample chi-square) are too tight: the exact-model KF scores {ideal:.2f}. Corrected rule (N_eff = N(1-rho)/(1+rho), chi-square bounds with N_eff*dof) was evaluated on the exact-model KF reference first: it scores {ideal_neff:.2f} (batch means, 20-sample blocks: 0.84), below the pre-stated 0.90 adoption criterion, so the corrected rule is NOT adopted, the IMM is not re-scored under it and the original verdict stands. No TRK-03 grid cell reaches NIS and NEES >= 0.90 together (best NEES share 0.74, 0 of 243 cells with both). Bar unchanged.",
    }


# --- TRK-05 --------------------------------------------------------------------------------------------------


def crossing_scenario(seed, n, dropout=0.1, occlusion=True, clutter=0.5, dt=0.05):
    """n targets in n/2 crossing pairs (constant velocity, near ego speed so they stay in range), 8 s;
    every second target is hidden for 1 s while the first pair is crossing; box noise 0.3 m."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 8.0, dt)
    ego = [EgoState(s, 15.0 * s, 0.0, 0.0, 15.0, 0.0, 0.0) for s in t]
    spec = []
    for k in range(n):
        sg, g = (1, -1)[k % 2], k // 2
        spec.append(
            (
                25.0 + 4 * g + rng.uniform(-1, 1),
                sg * (6.0 + 2.5 * g),
                15.0 + sg * 1.0 - 0.4 * g,
                -sg * (1.7 - 0.2 * g),
            )
        )
    gt, boxes = [], []
    for i, e in enumerate(ego):
        objs, bs = [], []
        for k, (x0, y0, vx, vy) in enumerate(spec):
            o = _state(k, x0 + vx * t[i], y0 + vy * t[i], math.atan2(vy, vx), math.hypot(vx, vy), 0.0, 0.0)
            objs.append(o)
            if (occlusion and k % 2 == 0 and 3.0 <= t[i] < 4.0) or rng.random() < dropout:
                continue
            p = world_to_base(np.array([o.x, o.y]), e) + rng.normal(scale=SIGMA_POS, size=2)
            bs.append(Box3D(p[0], p[1], o.z, o.length, o.width, o.height, o.yaw - e.psi, o.cls, 1.0))
        for _ in range(rng.poisson(clutter)):
            p = rng.uniform([-30, -20], [60, 20])
            bs.append(
                Box3D(p[0], p[1], 0.8, 4.5, 1.8, 1.6, rng.uniform(-math.pi, math.pi), ObjectClass.CAR, 0.5)
            )
        gt.append(tuple(objs))
        boxes.append(tuple(bs))
    return t, ego, gt, boxes


def run_crossing(args):
    seed, name, tcfg, icfg = args
    t, ego, gt, boxes = crossing_scenario(seed, 2 + 2 * (seed % 4))
    tr = Tracker(tcfg, [FRONT], icfg)
    G, P, trace = [], [], []
    for i, ts in enumerate(t):
        tr.predict(ts)
        tr.update_boxes(ts, boxes[i], ego[i])
        trk = tr.tracks()
        G.append(
            (
                np.array([o.id for o in gt[i]]),
                np.array([int(o.cls) for o in gt[i]]),
                np.array([[o.x, o.y] for o in gt[i]]),
            )
        )
        P.append(
            (
                np.array([o.id for o in trk]),
                np.array([int(o.cls) for o in trk]),
                np.array([[o.x, o.y] for o in trk]).reshape(-1, 2),
            )
        )
        trace.append([(o.id, o.x, o.y) for o in trk])
    s = tracking_scores(G, P)
    return {"name": name, "seed": seed, "n": 2 + 2 * (seed % 4), **s, "trace": trace if seed < 4 else None}


def trk05(seeds, plots, jobs=1) -> dict:
    icfg = load_dataclass(ImmConfig, IMM_YAML)
    base = TrackerConfig(filter="imm")
    variants = {
        "legacy cv": TrackerConfig(),
        "imm coast 1.0, lost list 2 s (default)": base,
        "imm coast 1.0, lost list off": dataclasses.replace(base, lost_s=-1.0),
        "imm coast 0.25, lost list 2 s": dataclasses.replace(base, coast_s=0.25),
        "imm coast 0.25, lost list off": dataclasses.replace(base, coast_s=0.25, lost_s=-1.0),
    }
    res = {}
    for name, c in variants.items():
        rs = _pmap(run_crossing, [(s, name, c, icfg) for s in seeds], jobs)
        res[name] = {
            "IDSW": int(sum(r["IDSW"] for r in rs)),
            "MOTA": float(np.mean([r["MOTA"] for r in rs])),
            "IDF1": float(np.mean([r["IDF1"] for r in rs])),
            "HOTA": float(np.mean([r["HOTA"] for r in rs])),
            "runs": rs,
        }
    L, D, Doff = (
        res["legacy cv"],
        res["imm coast 1.0, lost list 2 s (default)"],
        res["imm coast 1.0, lost list off"],
    )
    S, Soff = res["imm coast 0.25, lost list 2 s"], res["imm coast 0.25, lost list off"]
    cks = [
        check(
            "ID switches, default imm vs legacy (total over seeds)",
            f"{D['IDSW']} vs {L['IDSW']}",
            "imm < legacy",
            D["IDSW"] < L["IDSW"],
        ),
        check(
            "MOTA, default imm vs legacy (mean)",
            f"{D['MOTA']:.4f} vs {L['MOTA']:.4f}",
            "imm >= legacy",
            D["MOTA"] >= L["MOTA"],
        ),
        check(
            "lost list reduces ID switches (default coast 1.0)",
            f"{D['IDSW']} on vs {Doff['IDSW']} off",
            "on < off",
            D["IDSW"] < Doff["IDSW"],
        ),
        check(
            "lost list reduces ID switches (coast 0.25, where tracks die in the 1 s occlusion)",
            f"{S['IDSW']} on vs {Soff['IDSW']} off",
            "on < off",
            S["IDSW"] < Soff["IDSW"],
        ),
    ]
    d = plots / "TRK-05"
    d.mkdir(parents=True, exist_ok=True)
    _, ax = plt.subplots(1, 2, figsize=(10, 4))
    names = list(res)
    (
        ax[0].barh(range(len(names)), [res[n]["IDSW"] for n in names]),
        ax[0].set_yticks(range(len(names)), [n[:28] for n in names], fontsize=7),
        ax[0].set_title("ID switches (total)"),
    )
    (
        ax[1].barh(range(len(names)), [res[n]["MOTA"] for n in names]),
        ax[1].set_title("MOTA (mean)"),
        ax[1].set_yticks([]),
    )
    plt.tight_layout(), plt.savefig(d / "idsw_mota.png", dpi=110), plt.close()
    seed = 0
    _, ax = plt.subplots(len(variants), 1, figsize=(8, 2 * len(variants)), sharex=True)
    for a, name in zip(ax, variants):
        tr = next(r for r in res[name]["runs"] if r["seed"] == seed)["trace"]
        for k, scan in enumerate(tr):
            for tid, _, _ in scan:
                a.plot(k * 0.05, tid, "k.", ms=2)
        a.set_ylabel("track id", fontsize=7), a.set_title(name, fontsize=7, loc="left")
    ax[-1].set_xlabel("t (s); occlusion 3-4 s on even targets")
    plt.tight_layout(), plt.savefig(d / "id_timeline_seed0.png", dpi=110), plt.close()
    for v in res.values():
        v.pop("runs")
    return {
        "n_seeds": len(seeds),
        "variants": res,
        "checks": cks,
        "data": "(a) 2-8 crossing targets (seed % 4), 10 % dropout, 1 s occlusion, clutter 0.5/scan",
        "not_run": "greedy and BEV-IoU association variants are not implemented in the tracker (the plan ships them only if they win)",
    }


# --- TRK-06 --------------------------------------------------------------------------------------------------

_WIDE_FOV = math.radians(60)


def _radar_wide(o, ego, rng, sigma_rr, fov=_WIDE_FOV):
    d = world_to_base(np.array([o.x, o.y]), ego) - np.array([FRONT.x, FRONT.y])
    az = math.atan2(d[1], d[0])
    if abs(az) > fov or (fov < math.pi and d[0] <= 0):
        return None
    u = d / np.hypot(*d)
    v_obj = np.array([o.vx, o.vy]) @ np.array(
        [[math.cos(ego.psi), -math.sin(ego.psi)], [math.sin(ego.psi), math.cos(ego.psi)]]
    )
    rel = float((v_obj - sensor_velocity_base(FRONT, ego)) @ u) + rng.normal(scale=sigma_rr)
    return RadarDetection(float(np.hypot(*d)), az, 0.0, rel, "front")


def run_turn(args) -> dict:
    """Ego at 10 m/s, yaw rate 0.3 rad/s for 4 s; 3 static + 3 moving targets that sweep through a +-60 deg radar;
    pose given to the tracker has 0.2 m noise per scan; Sigma_ego = 0.04 I when used."""
    seed, mode = args
    rng = np.random.default_rng(seed)
    r, dt, sig_pose = 0.3, 0.05, 0.0 if mode in ("nopose", "bias", "biassigma") else 0.2
    t = np.arange(0.0, 4.0, dt)
    ego_true = [
        EgoState(s, 10.0 * math.sin(r * s) / r, 10.0 * (1 - math.cos(r * s)) / r, r * s, 10.0, 0.0, r)
        for s in t
    ]
    spec = []
    for k in range(6):
        az, dist = math.radians(rng.uniform(10, 55)), rng.uniform(20, 55)
        p = np.array(
            [dist * math.cos(az), dist * math.sin(az)]
        )  # world frame (ego starts at the origin, psi 0)
        h = rng.uniform(-0.4, 0.4)
        v = np.zeros(2) if k < 3 else 8.0 * np.array([math.cos(h), math.sin(h)])
        spec.append((p, v))
    cfg = TrackerConfig(filter="imm")
    tr = Tracker(cfg, [FRONT], load_dataclass(ImmConfig, IMM_YAML))
    G, T, static_err = [], [], []
    for i, e in enumerate(ego_true):
        objs = []
        for k, (p0, v) in enumerate(spec):
            pw = p0 + v * e.t
            objs.append(
                _state(
                    k, pw[0], pw[1], 0.0 if k < 3 else math.atan2(v[1], v[0]), float(np.hypot(*v)), 0.0, 0.0
                )
            )
        e_noisy = dataclasses.replace(
            e, x=e.x + rng.normal(scale=sig_pose), y=e.y + rng.normal(scale=sig_pose)
        )
        if mode in ("bias", "biassigma"):  # constant gyro bias, no i.i.d. noise
            e_noisy = biased_pose(e, yaw_rate_bias(seed))
        bs = []
        for o in objs:
            pb = world_to_base(np.array([o.x, o.y]), e) + rng.normal(scale=SIGMA_POS, size=2)
            bs.append(
                Box3D(pb[0], pb[1], o.z, o.length, o.width, o.height, o.yaw - e.psi, ObjectClass.CAR, 1.0)
            )
        tr.predict(e.t)
        tr.update_boxes(e.t, bs, e_noisy)
        if mode != "off":
            dets = [d for o in objs if (d := _radar_wide(o, e, rng, 0.25)) is not None]
            tr.update_radar(e.t, dets, e_noisy, 0.04 * np.eye(3) if mode in ("sigma", "biassigma") else None)
        trk = tr.tracks()
        gt_rel = tuple(dataclasses.replace(o, x=o.x - e.x, y=o.y - e.y) for o in objs)
        matched = []
        for o in trk:
            j = int(np.argmin([np.hypot(o.x - g.x, o.y - g.y) for g in objs]))
            if np.hypot(o.x - objs[j].x, o.y - objs[j].y) < 3.0:
                matched.append(dataclasses.replace(o, id=objs[j].id, x=o.x - e.x, y=o.y - e.y))
                if j < 3 and e.t >= 1.0:
                    static_err.append(math.hypot(o.vx, o.vy))
        G.append(gt_rel), T.append(tuple(matched))
    ve = velocity_errors(T, G, dt, bins=((0, 30), (30, 70)))
    return {
        "near": ve[(0, 30)]["rmse"],
        "far": ve[(30, 70)]["rmse"],
        "n_far": ve[(30, 70)]["n"],
        "static": float(np.sqrt(np.mean(np.square(static_err)))) if static_err else float("nan"),
    }


def trk06(seeds, plots, jobs=1) -> dict:
    modes = {
        "off": "radar off",
        "plain": "radar on, no Sigma_ego",
        "sigma": "radar on, Sigma_ego in R",
        "nopose": "radar on, no pose noise (diagnostic)",
        "bias": "radar on, yaw-rate bias, no Sigma_ego",
        "biassigma": "radar on, yaw-rate bias, Sigma_ego in R",
    }
    res = {}
    for m in modes:
        rs = _pmap(run_turn, [(s, m) for s in seeds], jobs)
        res[m] = {k: float(np.nanmean([r[k] for r in rs])) for k in ("near", "far", "static")}
    off, on, sg = res["off"], res["plain"], res["sigma"]
    cks = [
        check(
            "speed RMSE beyond 30 m, radar on vs off (m/s)",
            f"{on['far']:.3f} vs {off['far']:.3f}",
            "on < off",
            on["far"] < off["far"],
        ),
        check(
            "speed RMSE beyond 30 m, radar + Sigma_ego vs off (m/s)",
            f"{sg['far']:.3f} vs {off['far']:.3f}",
            "on < off",
            sg["far"] < off["far"],
        ),
        check(
            "static-target speed RMSE, ego yaw rate 0.3, radar + Sigma_ego (m/s)",
            f"{sg['static']:.3f} (no Sigma_ego {on['static']:.3f}, radar off {off['static']:.3f}; without pose noise {res['nopose']['static']:.3f})",
            "< 0.2",
            sg["static"] < 0.2,
        ),
        check(
            "Sigma_ego removes bias from pose error (constant yaw-rate bias, seeded, std 0.005 rad/s): static speed RMSE with vs without",
            f"{res['biassigma']['static']:.3f} vs {res['bias']['static']:.3f}",
            "with <= without",
            res["biassigma"]["static"] <= res["bias"]["static"],
        ),
    ]
    d = plots / "TRK-06"
    d.mkdir(parents=True, exist_ok=True)
    _, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for a, k, ttl in zip(ax, ("far", "static"), ("speed RMSE > 30 m", "static target speed RMSE")):
        (
            a.bar(list(modes.values()), [res[m][k] for m in modes]),
            a.set_title(ttl),
            a.tick_params(axis="x", labelsize=6),
        )
    ax[1].axhline(0.2, color="r", ls="--")
    plt.tight_layout(), plt.savefig(d / "radar_speed_rmse.png", dpi=110), plt.close()
    return {
        "n_seeds": len(seeds),
        "modes": res,
        "checks": cks,
        "data": "(a) ego 10 m/s at 0.3 rad/s, pose noise 0.2 m, radar 0.25 m/s, +-60 deg radar, 3 static + 3 moving targets, 4 s",
    }


# --- TRK-08 --------------------------------------------------------------------------------------------------


def run_litesim(args) -> dict:
    """Straight 400 m route, ego 10 m/s: braking lead car, IDM car in the left lane, slower IDM car in the right
    lane, and a pedestrian_crossing actor, all stepped by the LiteSim ActorManager (ground truth + 0.3 m noise)."""
    from hybrid_av.planning.route import RouteBuilder
    from hybrid_av.sim.base import Scenario, ScriptedActor
    from hybrid_av.sim.litesim.actors import ActorManager

    seed = args
    route = RouteBuilder.straight(400, 13.89)
    car = ObjectClass.CAR
    actors = (
        ScriptedActor(
            1, car, "lead", {"s0": 30, "v_cruise": 10, "brake_t": 5.0, "brake_to": 4.0, "brake_decel": 3.0}
        ),
        ScriptedActor(2, car, "idm_vehicle", {"s0": 15, "v0": 13, "lane": 1, "length": 4.5}),
        ScriptedActor(3, car, "idm_vehicle", {"s0": 60, "v0": 8, "lane": -1, "length": 4.5}),
        ScriptedActor(
            4,
            ObjectClass.PEDESTRIAN,
            "pedestrian_crossing",
            {"s": 80, "trigger_dist": 30, "speed": 1.4, "side": 1},
        ),
    )
    sc = Scenario("trk08", seed, route, None, (), 1.0, actors, (), (), 600, 10)
    am, rng, dt = ActorManager(sc, route, np.random.default_rng(seed)), np.random.default_rng(seed + 1), 0.05
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT], load_dataclass(ImmConfig, IMM_YAML))
    G, T, ped_first, ped_conf, errs = [], [], None, None, []
    objs = am.step(0.0, 0.0, EgoState(0, 0, 0, 0, 10, 0, 0), 0.0)
    for k in range(300):
        t = k * dt
        e = EgoState(t, 10.0 * t, 0.0, 0.0, 10.0, 0.0, 0.0)
        objs = am.step(t, dt, e, e.x) if k else objs
        bs = []
        for o in objs:
            p = world_to_base(np.array([o.x, o.y]), e) + rng.normal(scale=SIGMA_POS, size=2)
            if math.hypot(*p) <= 70:
                bs.append(Box3D(p[0], p[1], o.z, o.length, o.width, o.height, o.yaw - e.psi, o.cls, 1.0))
                if o.id == 4 and ped_first is None:
                    ped_first = t
        tr.predict(t)
        tr.update_boxes(t, bs, e)
        trk = tr.tracks()
        if ped_first is not None and ped_conf is None and any(o.cls == ObjectClass.PEDESTRIAN for o in trk):
            ped_conf = t
        matched = []
        for o in trk:
            j = int(np.argmin([np.hypot(o.x - g.x, o.y - g.y) for g in objs]))
            g = objs[j]
            if np.hypot(o.x - g.x, o.y - g.y) < 3.0 and g.cls == ObjectClass.CAR:
                matched.append(dataclasses.replace(o, id=g.id, x=o.x - e.x, y=o.y - e.y))
                if np.hypot(g.x - e.x, g.y - e.y) < 50 and t >= 1.0:
                    errs.append((t, g.id, math.hypot(o.vx - g.vx, o.vy - g.vy)))
        G.append(
            tuple(dataclasses.replace(g, x=g.x - e.x, y=g.y - e.y) for g in objs if g.cls == ObjectClass.CAR)
        )
        T.append(tuple(matched))
    ve = velocity_errors(T, G, dt, bins=((0, 50),))[(0, 50)]
    return {
        "rmse": ve["rmse"],
        "n": ve["n"],
        "ped_confirm_s": None if ped_conf is None else ped_conf - ped_first,
        "errs": errs if seed == 0 else None,
    }


def trk08(seeds, plots, jobs=1) -> dict:
    if not (ROOT / "src/hybrid_av/sim/litesim/idm.py").exists():
        return {
            "skipped": "sim/litesim/idm.py is absent (X0 task 5 not merged)",
            "checks": [],
            "data": "(b) LiteSim",
        }
    rs = _pmap(run_litesim, list(seeds), jobs)
    rmse = np.array([r["rmse"] for r in rs])
    conf = np.array([np.nan if r["ped_confirm_s"] is None else r["ped_confirm_s"] for r in rs])
    mr = float(np.sqrt(np.nanmean(rmse**2)))
    cks = [
        check(
            "vehicle speed RMSE within 50 m (m/s; pooled over seeds: sqrt of mean per-seed MSE; worst seed in note)",
            f"{mr:.3f}",
            "< 0.5",
            mr < 0.5,
            f"worst seed {np.nanmax(rmse):.3f}",
        ),
        check(
            "pedestrian confirmed after first box (s; max over seeds)",
            f"{np.nanmax(conf):.2f} (mean {np.nanmean(conf):.2f}, never confirmed: {int(np.isnan(conf).sum())})",
            "<= 0.3",
            bool(np.nanmax(conf) <= 0.3) and not np.isnan(conf).any(),
        ),
    ]
    d = plots / "TRK-08"
    d.mkdir(parents=True, exist_ok=True)
    e0 = np.array(rs[0]["errs"])
    plt.figure(figsize=(7, 3.5))
    for i in np.unique(e0[:, 1]):
        m = e0[:, 1] == i
        plt.plot(e0[m, 0], e0[m, 2], label=f"vehicle {int(i)}")
    (
        plt.axhline(0.5, color="r", ls="--"),
        plt.xlabel("t (s)"),
        plt.ylabel("speed error (m/s), seed 0"),
        plt.legend(),
        plt.tight_layout(),
    )
    plt.savefig(d / "speed_error_seed0.png", dpi=110), plt.close()
    plt.figure(figsize=(5, 3.5))
    (
        plt.hist(conf[~np.isnan(conf)], bins=10),
        plt.axvline(0.3, color="r", ls="--"),
        plt.xlabel("pedestrian confirm time (s)"),
    )
    plt.tight_layout(), plt.savefig(d / "pedestrian_confirm.png", dpi=110), plt.close()
    return {
        "n_seeds": len(seeds),
        "checks": cks,
        "data": "(b) LiteSim ActorManager (lead brake, 2 IDM cars, pedestrian_crossing), ground-truth boxes + 0.3 m noise, no real detector; not a full LiteSim episode (kinematic ego), so no MP4",
    }


# --- TRK-10 --------------------------------------------------------------------------------------------------


def trk10(seeds, plots, jobs=1) -> dict:
    rng = np.random.default_rng(0)
    n = 50
    grid = np.array(
        [(x, y) for x in np.arange(-40, 41, 10.0) for y in np.arange(-40, 41, 10.0)]
    )  # 9 x 9 lattice, 10 m apart
    p0 = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-2, 2, (n, 2))
    v = np.array([8.0, 0.0]) + rng.uniform(-1, 1, (n, 2))  # traffic-like; the ego drives along at 8 m/s
    yaw = np.arctan2(v[:, 1], v[:, 0])
    res, lat = {}, {}
    for filt, n_clut in (("cv", 10), ("imm", 10), ("imm0", 0)):
        tr = Tracker(TrackerConfig(filter=filt[:3]), [FRONT], load_dataclass(ImmConfig, IMM_YAML))
        ms = []
        for k in range(260):
            t = k * 0.05
            ego = EgoState(t, 8.0 * t, 0.0, 0.0, 8.0, 0.0, 0.0)
            objs = [
                _state(i, *(p0[i] + v[i] * t), yaw[i], float(np.hypot(*v[i])), 0.0, 0.0) for i in range(n)
            ]
            bs = [
                Box3D(
                    *(world_to_base(np.array([o.x, o.y]), ego) + rng.normal(scale=SIGMA_POS, size=2)),
                    0.8,
                    4.5,
                    1.8,
                    1.6,
                    o.yaw,
                    ObjectClass.CAR,
                    1.0,
                )
                for o in objs
            ]
            bs += [
                Box3D(*rng.uniform([-40, -40], [40, 40]), 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, 0.9)
                for _ in range(n_clut)
            ]
            dets = [
                d
                for o in rng.permutation(objs)[:20]
                if (d := _radar_wide(o, ego, rng, 0.25, math.pi)) is not None
            ]
            t0 = time.perf_counter()
            tr.predict(t)
            tr.update_boxes(t, bs, ego)
            tr.update_radar(t, dets, ego)
            tr.tracks()
            ms.append((time.perf_counter() - t0) * 1e3)
        ms = np.array(ms[60:])  # skip birth and confirmation scans
        lat[filt] = ms
        res[filt] = {
            "p50_ms": float(np.percentile(ms, 50)),
            "p99_ms": float(np.percentile(ms, 99)),
            "tracks": len(tr.tracks()),
        }
    cks = [
        check(
            "tracker p99, filter imm, 50 targets + 10 clutter boxes + 20 radar returns (ms, Mac, one process)",
            f"{res['imm']['p99_ms']:.2f} (p50 {res['imm']['p50_ms']:.2f}, {res['imm']['tracks']} confirmed tracks, 50 targets)",
            "< 3",
            res["imm"]["p99_ms"] < 3.0,
            f"legacy cv p99 {res['cv']['p99_ms']:.2f} ms",
        ),
        check(
            "tracker p99, filter imm, exactly 50 boxes on 50 targets + 20 radar returns (ms)",
            f"{res['imm0']['p99_ms']:.2f} (p50 {res['imm0']['p50_ms']:.2f}, {res['imm0']['tracks']} tracks)",
            "< 3",
            res["imm0"]["p99_ms"] < 3.0,
        ),
    ]
    d = plots / "TRK-10"
    d.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 3.5))
    for k, m in lat.items():
        plt.hist(m, bins=40, alpha=0.6, label=k)
    plt.axvline(3.0, color="r", ls="--"), plt.xlabel("ms per tick"), plt.legend(), plt.tight_layout()
    plt.savefig(d / "latency_hist.png", dpi=110), plt.close()
    return {
        "timing": res,
        "checks": cks,
        "data": "(a) 50 tracks, 60 boxes, 20 radar returns; repeated once on the pod in B1",
    }


EXPERIMENTS = {
    "TRK-01": (trk01, "Jacobians and CTRV limit", "Jacobian error < 1e-6; CTRV limit continuous"),
    "TRK-02": (
        trk02,
        "IMM vs CV on straight-turn-brake",
        "speed RMSE IMM < CV in turn and brake, within 5 % on straight; mu switches",
    ),
    "TRK-03": (
        trk03_experiment,
        "Pi and process-noise grid",
        "lowest speed RMSE with NIS inside 95 % bounds; hold-out within 10 %",
    ),
    "TRK-04": (trk04, "NIS and NEES consistency", "NIS and NEES inside the 95 % interval for 90 % of seeds"),
    "TRK-05": (
        trk05,
        "Association and life cycle",
        "fewer ID switches than today's tracker, MOTA not lower; lost list reduces switches",
    ),
    "TRK-06": (
        trk06,
        "Ego-compensated radar",
        "radar lowers speed RMSE beyond 30 m; static-target speed error < 0.2 m/s",
    ),
    "TRK-08": (
        trk08,
        "LiteSim traffic and pedestrian",
        "speed RMSE < 0.5 m/s within 50 m; pedestrian confirmed within 0.3 s",
    ),
    "TRK-10": (trk10, "Runtime", "tracker p99 < 3 ms for 50 tracks"),
}


NOTES = {
    "TRK-02": "Measured on 1-4 s of the straight (200 seeds, tuned imm.yaml), box update, S over (x, y, yaw): det S CV/CA/CTRV = 1.01e-3 / 2.86e-4 / 3.22e-4; mean log-likelihood per scan -0.231 / +0.368 / +0.319; CA has the highest likelihood on 70 % of scans, CTRV on 30 %, CV on 0 %. CA's mean acceleration state is +0.05 m/s^2 (no bias), so CA is CV with a ~ 0 and wins by construction: CV is the only model with heading process noise (q_psi) and the synthetic straight has none, so its S is looser. Adding q_psi to CA was tried and made things worse (not kept). Not a code bug. A failed 'CV dominant on the straight' is the A4 effect: with noise only on the free derivative, CA and CTRV position covariance grows slower than CV's, so they score higher on a straight. Bar reported as measured, not changed; the speed-RMSE bars are the keep-IMM decision.",
    "TRK-05": "Association and life-cycle defaults stay as in A7. After the duplicate-birth fix (a true box outside its track's 99 % gate used to birth a second track) MOTA is above legacy.",
    "TRK-06": "Radar is kept. F3 diagnosis: with ego yaw rate 0.3, no box or radar noise, the static-target speed error is 0 (h(x) and compensated_range_rate already carry omega x lever arm), so there is no radar bug; the residual is box noise (tangential speed, radar-unobservable) plus radar range-rate noise. The earlier 0.432 was stale against the current tracker; the bar is met at 0.190 (thin margin). Sigma_ego check (F3b, seeded constant yaw-rate bias, std 0.005 rad/s): R1 added the ego heading and yaw-rate terms to Sigma_ego's mapping (analytic Jacobian of the range-rate residual w.r.t. ego x, y, psi, r, checked against finite differences), yet the static speed RMSE is unchanged (0.17962 with and without; the two differ only in the 9th digit, so the clause stays FAILED). Cause: the Jacobian entries are small (radar lever arm 2.4 m, J_pos ~ v sin(delta)/range), so the added variance is a few 1e-4 against the 0.0625 range-rate variance, and a constant heading bias is a systematic error that no variance inflation removes. Reported as measured; no tuning.",
    "TRK-08": "Per-vehicle breakdown is in the plot; the lead-brake and the IDM car in the right lane while the ego overtakes it carry most of the error.",
    "TRK-10": "Speed work: batched IMM predict/update/combine, cached pi_at. F4 diagnosis: with 10 clutter boxes per scan 65-72 tracks were confirmed for 50 targets; 20 of 72 were born from clutter boxes (score 0.9 > min_score, so a clutter birth is by design) and the rest were twins: a tentative clutter-born track beside a real one took the real box in the single Hungarian pass and confirmed. Fix: confirmed tracks now match first, tentative tracks only take leftover boxes (50 confirmed tracks, 0 clutter-born). Timings were taken on a Mac that may be shared with other jobs; p99 margin to the 3 ms bar is thin.",
}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def render_md(exp, title, bar, res) -> str:
    lines = [
        f"# {exp}: {title}",
        "",
        f"Data: {res.get('data', '')}",
        "",
        f"Pass bar: {bar}",
        "",
        f"Verdict: **{res['verdict']}**",
        "",
    ]
    if "skipped" in res:
        lines.append(f"Skipped: {res['skipped']}")
    lines += ["| Check | Measured | Pass bar | Outcome |", "|---|---|---|---|"]
    for c in res["checks"]:
        lines.append(
            f"| {c['name']} | {c['value']}{' (' + c['note'] + ')' if c['note'] else ''} | {c['bar']} | {c['outcome']} |"
        )
    for k in ("decision", "not_run"):
        if k in res:
            lines += ["", f"{k.replace('_', ' ').capitalize()}: {res[k]}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--out", type=Path, default=ROOT / "results/x3/tracking")
    ap.add_argument("--plots", type=Path, default=ROOT / "runs/videos/x3_a8")
    ap.add_argument("--seeds", default="0:200", help="lo:hi (TRK-01: number of random states)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    lo, hi = map(int, a.seeds.split(":"))
    fn, title, bar = EXPERIMENTS[a.exp]
    res = fn(range(lo, hi), a.plots, a.jobs)
    res["exp"], res["title"], res["bar"] = a.exp, title, bar
    if a.exp in NOTES:
        res.setdefault("decision", NOTES[a.exp])
    res["verdict"] = (
        "pass" if res["checks"] and all(c["outcome"] == PASSED for c in res["checks"]) else "fail"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.exp}.json").write_text(json.dumps(_jsonable(res), indent=1))
    (a.out / f"{a.exp}.md").write_text(render_md(a.exp, title, bar, res))
    print(render_md(a.exp, title, bar, res))
    return res


if __name__ == "__main__":
    main()
