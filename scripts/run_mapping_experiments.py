"""S1 mapping experiments M1-E1 .. M1-E9 (Plan X3 task A23).

    uv run python scripts/run_mapping_experiments.py --exp M1-E1 --out results/x3/mapping [--seeds 0:20]

Each run writes <exp>.json and <exp>.md (table with the pass bar and the verdict per check) and PNG plots, key
frames and MP4s under --plots/<exp>/. Data: (a) synthetic clouds ray-cast from a generated 3D scene, (b) LiteSim
`lidar2d` / ActorManager. (c) KITTI and SemanticKITTI are not on this Mac (no velodyne scans, no labels): those parts
are recorded as `skipped: <reason>`. Timings are wall clock on a shared Mac; the load average is stored with them.
Nothing here is tuned toward a bar: the thresholds are the plan's."""

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from hybrid_av.eval.synthetic_targets import FRONT, _radar, _state
from hybrid_av.geometry import world_to_base
from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.dynamic import radar_dynamic_cells
from hybrid_av.mapping.fleet_map import FleetMap, fill_unknown
from hybrid_av.mapping.ground import segment_ground
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.perception.base import Box3D
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass, ObjectState

try:
    from hybrid_av.sim.litesim.lidar2d import lidar2d

    HAVE_LIDAR2D = True
except ImportError:  # X0 task 5 not merged
    HAVE_LIDAR2D = False
try:
    from hybrid_av.sim.litesim.occlusion import visible  # noqa: F401

    HAVE_OCCLUSION = True
except ImportError:  # X7 A2 not merged
    HAVE_OCCLUSION = False

ROOT = Path(__file__).resolve().parents[1]
PASSED, FAILED, THEORY = "PASSED", "FAILED", "THEORETICAL FAILURE"
KITTI_SKIP = (
    "skipped: (c) KITTI and SemanticKITTI: no velodyne scans or labels on this Mac (~/data has poses only)"
)
SENSOR_Z = 1.9  # m above ground, ground at z = 0 in the synthetic scene
LIDAR_SIGMA = 0.02  # m range noise (HDL-class spec)
RES = 0.2
GROUND_Z0 = (
    0.07  # ground plane height: off the voxel boundary at z = 0, where 2 cm noise would flip whole layers
)


def check(name, value, bar, ok, note="", fail=FAILED) -> dict:
    return {"name": name, "value": value, "bar": bar, "outcome": PASSED if ok else fail, "note": note}


def info(name, value, note="") -> dict:
    return {"name": name, "value": value, "bar": "reported, no bar", "outcome": "REPORTED", "note": note}


def load_avg() -> list[float]:
    return [round(v, 2) for v in os.getloadavg()]


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


# --- synthetic 3D scene (a) -----------------------------------------------------------------------------


def default_boxes(kerb=False, walls=True, cars=True, features=False):
    """Axis-aligned boxes (lo, hi) in world metres, ground at z = 0: street walls, parked cars, optional kerb."""
    b = []
    if walls:
        b += [((-300, 14.07, -5), (300, 16, 6)), ((-300, -16, -5), (300, -14.07, 6))]
    if cars:
        b += [
            ((x - 2.25, y - 0.95, 0.0), (x + 2.25, y + 0.95, 1.5))
            for x, y in ((12, 4.5), (-9, -5), (27, -4.5), (45, 5))
        ]
    if (
        features
    ):  # buildings and posts of varied size jutting into the street: gives ICP something to hold in x
        fr = np.random.default_rng(7)
        for k in range(14):
            x, side = -30 + k * 6.5 + fr.uniform(-1.5, 1.5), 1 if k % 2 else -1
            sx, sy, h = fr.uniform(1.0, 4.5), fr.uniform(1.0, 4.0), fr.uniform(1.5, 5.0)
            y0 = side * fr.uniform(8.0, 13.0)
            b += [((x, min(y0, y0 + side * sy), 0.0), (x + sx, max(y0, y0 + side * sy), h))]
    if kerb:
        b += [((-300, 6.0, 0.0), (300, 7.0, GROUND_Z0 + 0.15))]
    return [(np.array(lo, float), np.array(hi, float)) for lo, hi in b]


def cast(origin, boxes, slope=0.0, n_az=4000, n_el=32, el=(-24.0, 2.0), sigma=0.0, rng=None, max_range=100.0):
    """Ray-cast a multi-beam LiDAR at `origin` against the ground plane z = slope * x and the boxes.

    Returns (points (N,3) world, ring (N,) uint16, is_ground (N,) bool). Range noise sigma along the ray."""
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    e = np.radians(np.linspace(el[0], el[1], n_el))
    A, E = np.meshgrid(az, e)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    ring = np.repeat(np.arange(n_el, dtype=np.uint16), n_az)
    o = np.asarray(origin, float)
    t = np.full(len(d), np.inf)
    ground = np.zeros(len(d), bool)
    den = d[:, 2] - slope * d[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (slope * o[0] + GROUND_Z0 - o[2]) / den
        ok = (den < 0) & (tg > 0)
        t[ok], ground[ok] = tg[ok], True
        for lo, hi in boxes:
            t1, t2 = (lo - o) / d, (hi - o) / d
            tn, tf = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            hit = (tn <= tf) & (tn > 0) & (tn < t)
            t[hit], ground[hit] = tn[hit], False
    m = np.isfinite(t) & (t <= max_range)
    t, d, ring, ground = t[m], d[m], ring[m], ground[m]
    if sigma:
        t = t + rng.normal(0.0, sigma, len(t))
    return o + d * t[:, None], ring, ground


def voxel_downsample(p, res=RES):
    """One point per `res` voxel (the first): the 0.2 m downsampling of M1-E1."""
    c = np.floor(p / res).astype(np.int64)
    key = ((c[:, 0] + 1000) * 2003 + (c[:, 1] + 1000)) * 101 + (c[:, 2] + 50)
    return p[np.unique(key, return_index=True)[1]]


# --- plotting and video helpers -------------------------------------------------------------------------


def _dir(plots, exp):
    d = Path(plots) / exp
    d.mkdir(parents=True, exist_ok=True)
    return d


def box_poly(x, y, length, width, yaw, **kw):
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(a * length / 2, b * width / 2) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return Polygon([(x + c * u - s * w, y + s * u + c * w) for u, w in corners], closed=True, **kw)


def save_video(draw, n, out_dir, name, keys, fps=10):
    """draw(ax, i) paints frame i. Writes <name>.mp4 and <name>_<tag>.png for each (tag, index) in `keys`."""
    out_dir = Path(out_dir)
    tmp = out_dir / f"_{name}_frames"
    tmp.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=80)
    key_idx = dict(keys)
    for i in range(n):
        ax.clear()
        draw(ax, i)
        fig.savefig(tmp / f"f{i:04d}.png")
        for tag, k in key_idx.items():
            if k == i:
                fig.savefig(out_dir / f"{name}_{tag}.png")
    plt.close(fig)
    if shutil.which("ffmpeg") and n:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp / "f%04d.png"),
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                str(out_dir / f"{name}.mp4"),
            ],
            check=True,
        )
    shutil.rmtree(tmp)
    return str(out_dir / f"{name}.mp4")


# --- M1-E1: update timing --------------------------------------------------------------------------------


def m1_e1(seeds, plots, frames=200):
    """(a) 130 k-point clouds. Per frame: the grid update on the raw cloud, the same after 0.2 m downsampling
    (the downsample time included), and the whole mapping chain (ground + downsample + update + costmap)."""
    rng = np.random.default_rng(0)
    base = []
    for k in range(min(30, frames)):  # up to 30 poses along the street, 130 k points each
        p, ring, _ = cast((k * 1.0, 0.0, SENSOR_Z), default_boxes(), n_az=6000, sigma=LIDAR_SIGMA, rng=rng)
        keep = rng.permutation(len(p))[:130_000]
        base.append((p[keep] - [k * 1.0, 0.0, 0.0], ring[keep]))
    n_pts = int(np.mean([len(b[0]) for b in base]))
    t_raw, t_ds, t_chain, n_ds = [], [], [], []
    load0 = load_avg()
    for mode in ("raw", "ds", "chain"):
        g = VoxelGrid()
        for i in range(frames):
            pb, ring = base[i % len(base)]
            ego = np.array([float(i), 0.0, 0.0])
            po = pb + ego
            t0 = time.perf_counter()
            if mode == "chain":
                segment_ground(pb, ring)
            if mode != "raw":
                po = voxel_downsample(po)
            g.scroll(ego)
            g.update(po, ego + [0, 0, SENSOR_Z])
            if mode == "chain":
                build_costmap(
                    g, np.full((400, 400), np.nan), None, np.zeros((400, 400), bool), r_inscribed=1.0, k=3.0
                )
            dt = (time.perf_counter() - t0) * 1e3
            {"raw": t_raw, "ds": t_ds, "chain": t_chain}[mode].append(dt)
            if mode == "ds":
                n_ds.append(len(po))
    load1 = load_avg()
    stat = lambda a: {"p50": pct(a, 50), "p99": pct(a, 99), "max": float(np.max(a)), "n": len(a)}
    timing = {"raw_ms": stat(t_raw), "downsampled_ms": stat(t_ds), "chain_ms": stat(t_chain)}
    ld = f"load avg before {load0}, after {load1}"
    checks = [
        check(
            "update p99 with 0.2 m downsampling, 130 k points (ms, Mac)",
            f"{timing['downsampled_ms']['p99']:.1f} (p50 {timing['downsampled_ms']['p50']:.1f}, "
            f"{np.mean(n_ds):.0f} points after downsampling)",
            "< 50",
            timing["downsampled_ms"]["p99"] < 50,
            ld,
        ),
        info(
            "update p99 on the raw cloud (ms)",
            f"{timing['raw_ms']['p99']:.1f} (p50 {timing['raw_ms']['p50']:.1f})",
            ld,
        ),
        info(
            "whole chain p99: ground + downsample + update + costmap (ms)",
            f"{timing['chain_ms']['p99']:.1f} (p50 {timing['chain_ms']['p50']:.1f})",
            ld,
        ),
    ]
    d = _dir(plots, "M1-E1")
    plt.figure(figsize=(7, 4))
    for k, a in (("raw", t_raw), ("downsampled", t_ds), ("chain", t_chain)):
        plt.hist(a, bins=40, alpha=0.6, label=k)
    plt.axvline(50, c="r", ls="--", label="50 ms bar")
    plt.xlabel("ms per frame")
    plt.legend()
    plt.savefig(d / "update_ms_hist.png", dpi=100)
    plt.close()
    return {
        "data": f"(a) {n_pts} points per cloud, {frames} frames; (c) KITTI skipped",
        "checks": checks,
        "timing": timing,
        "load_avg": load1,
        "load_avg_before": load0,
        "skipped": [KITTI_SKIP],
        "a26_triggered": timing["downsampled_ms"]["p99"] >= 50,
    }


# --- M1-E2: ghosts, polar versus exact free space, thin pole --------------------------------------------


def _dda(o, p):
    """Exact Amanatides-Woo traversal in cell units; the end cell is excluded."""
    c, end = np.floor(o).astype(int), np.floor(p).astype(int)
    d = p - o
    step = np.where(d > 0, 1, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tdelta = np.where(d != 0, np.abs(1.0 / d), np.inf)
        tmax = np.where(d != 0, (c + (step > 0) - o) / d, np.inf)
    out = []
    while (c != end).any() and len(out) < 2000:
        out.append(tuple(c))
        ax = int(np.argmin(tmax))
        c[ax] += step[ax]
        tmax[ax] += tdelta[ax]
    return out


def polar_vs_exact_iou(pts, org):
    g = VoxelGrid()
    g.update(pts, org)
    L = g.log_odds()
    lo = np.array(g._i0, float) * RES
    ref = np.zeros(L.shape, bool)
    for p in pts:
        for c in _dda((org - lo) / RES, (p - lo) / RES):
            if all(0 <= c[a] < L.shape[a] for a in range(3)):
                ref[c] = True
    hit = np.zeros(L.shape, bool)
    idx = np.floor((pts - lo) / RES).astype(int)
    idx = idx[((idx >= 0) & (idx < L.shape)).all(1)]
    hit[tuple(idx.T)] = True
    ref &= ~hit
    free = L < 0
    return float((free & ref).sum() / (free | ref).sum())


def _walls():
    return [
        ObjectState(100 + i, ObjectClass.UNKNOWN, x, y, 1.5, 0.0, lx, ly, 3.0, 0.0, 0.0)
        for i, (x, y, lx, ly) in enumerate([(25, 0, 1, 50), (-25, 0, 1, 50), (0, 25, 50, 1), (0, -25, 50, 1)])
    ]


def _scan(ego, objs, mount, slabs=((0.5, 0.9),)):
    pts, ids = lidar2d(ego, objs, slabs=slabs, mount_z=mount)
    return np.c_[pts[:, :2], pts[:, 2] + mount], ids


def ghost_run(speed, mount=0.7):
    """The box-crossing scene of test_moving_box_ghosts_below_2pct at a given speed."""
    walls, ego = _walls(), EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    org = np.array([0.0, 0.0, mount])
    g, swept = VoxelGrid(), np.zeros((400, 400, 32), bool)
    n = int(60 / (speed * 0.1))
    for k in range(n):
        car = ObjectState(
            1, ObjectClass.CAR, -30.0 + speed * 0.1 * k, 6.0, 0.75, 0.0, 4.5, 2.0, 1.5, speed, 0.0
        )
        g.update(_scan(ego, [*walls, car], mount)[0], org)
        swept |= g.occupied()
    base = VoxelGrid()
    for _ in range(60):
        base.update(_scan(ego, walls, mount)[0], org)
    for _ in range(10):  # the car has left: 1 s of scans of the empty scene
        g.update(_scan(ego, walls, mount)[0], org)
    ghosts = swept & ~base.occupied()
    return int(ghosts.sum()), float((g.occupied() & ghosts).sum() / max(ghosts.sum(), 1))


def pole_run(mount=0.7):
    """Ego passes a 0.2 m pole at 5 m/s, 4 m away, with walls behind it; the pole cell is read after every scan."""
    walls = _walls()
    pole = ObjectState(1, ObjectClass.UNKNOWN, 15.0, 0.3, 1.5, 0.0, 0.2, 0.2, 3.0, 0.0, 0.0)
    g = VoxelGrid()
    xs = range(
        int(np.floor(14.9 / RES)), int(np.floor(15.1 / RES - 1e-9)) + 1
    )  # cells under the pole footprint
    ys = range(int(np.floor(0.2 / RES)), int(np.floor(0.4 / RES - 1e-9)) + 1)
    hit_scans = occ_after_hit = occ_all = 0
    for k in range(60):
        ego = EgoState(0.1 * k, -20.0 + 0.5 * k, -4.0, 0.0, 5.0, 0.0, 0.0)
        pts, ids = _scan(ego, [*walls, pole], mount)
        g.scroll((ego.x, ego.y, 0.0))
        g.update(pts + [ego.x, ego.y, 0.0], np.array([ego.x, ego.y, mount]))
        i0 = g._i0
        occ = g.occupied()
        o = any(occ[cx - i0[0], cy - i0[1], :].any() for cx in xs for cy in ys)
        occ_all += o
        if (ids == 1).any():
            hit_scans += 1
            occ_after_hit += o
    return hit_scans, occ_after_hit, occ_all


def m1_e2(seeds, plots):
    skipped = [KITTI_SKIP.replace("KITTI and SemanticKITTI", "SemanticKITTI moving-object labels")]
    if not HAVE_LIDAR2D:
        return {
            "data": "(b) LiteSim",
            "checks": [],
            "skipped": ["skipped: sim/litesim/lidar2d.py is absent (X0 task 5)"],
        }
    checks, rows = [], []
    for sp in (5.0, 10.0, 15.0):
        n, frac = ghost_run(sp)
        rows.append((sp, n, frac))
        checks.append(
            check(
                f"ghost share of swept cells 1 s after a box crossing at {sp:g} m/s",
                f"{100 * frac:.2f} % of {n} ghost-prone cells",
                "< 2 %",
                n > 50 and frac < 0.02,
                "" if n > 50 else "too few swept cells to mean anything",
            )
        )
    rng = np.random.default_rng(0)
    org = np.array([0.1, 0.1, 0.1])
    az = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    a, e = np.meshgrid(az, np.radians(np.linspace(-25, 10, 16)))
    dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    pts = org + dirs * rng.uniform(5.0, 35.0, (len(dirs), 1))
    pts = pts[(pts[:, 2] > -1.5) & (pts[:, 2] < 4.7)]
    iou_r = polar_vs_exact_iou(pts, org)
    sp, _, _ = cast((0.0, 0.0, SENSOR_Z), default_boxes(), n_az=720, n_el=16, sigma=LIDAR_SIGMA, rng=rng)
    sp = sp[np.linalg.norm(sp - [0, 0, SENSOR_Z], axis=1) < 35]
    iou_s = polar_vs_exact_iou(sp, np.array([0.0, 0.0, SENSOR_Z]))
    checks += [
        check("polar vs exact DDA free-space IoU, random rays", f"{iou_r:.3f}", ">= 0.9", iou_r >= 0.9),
        check(
            "polar vs exact DDA free-space IoU, street scene (720 az x 16 rings)",
            f"{iou_s:.3f}",
            ">= 0.9",
            iou_s >= 0.9,
        ),
    ]
    hs, oh, oa = pole_run()
    checks.append(
        check(
            "0.2 m pole cell occupied after every scan that hits it",
            f"{oh} of {hs} scans (occupied after {oa} of 60 scans overall)",
            "all hit scans",
            hs > 0 and oh == hs,
            "survival bar is ours (test_thin_pole_survives_polar_carving)",
        )
    )
    d = _dir(plots, "M1-E2")
    plt.figure(figsize=(5, 3.5))
    plt.bar([f"{r[0]:g} m/s" for r in rows], [100 * r[2] for r in rows])
    plt.axhline(2, c="r", ls="--")
    plt.ylabel("ghost share, %")
    plt.savefig(d / "ghost_share.png", dpi=100)
    plt.close()
    _e2_video(d)
    return {
        "data": "(b) LiteSim lidar2d, planar rays at 0.7 m; (a) random and street rays for the polar-vs-exact "
        "IoU",
        "checks": checks,
        "skipped": skipped,
        "media": str(d),
    }


def _e2_video(d):
    walls, ego, mount, speed = _walls(), EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.7, 10.0
    org = np.array([0.0, 0.0, mount])
    g, frames = VoxelGrid(), []
    for k in range(70):
        car = ObjectState(
            1, ObjectClass.CAR, -30.0 + speed * 0.1 * k, 6.0, 0.75, 0.0, 4.5, 2.0, 1.5, speed, 0.0
        )
        g.update(_scan(ego, [*walls, car] if k < 60 else walls, mount)[0], org)
        frames.append((g.occupied()[:, :, 3:5].any(2).copy(), car.x if k < 60 else None))

    def draw(ax, i):
        occ, cx = frames[i]
        ax.imshow(occ.T, origin="lower", extent=(-40, 40, -40, 40), cmap="gray_r", vmin=0, vmax=1)
        if cx is not None:
            ax.add_patch(box_poly(cx, 6.0, 4.5, 2.0, 0.0, fc="none", ec="r"))
        ax.set_title(f"M1-E2 occupied cells, box at 10 m/s, scan {i} (10 Hz); car gone after 60")

    save_video(draw, len(frames), d, "ghosts_10mps", {"start": 0, "critical": 40, "end": 69}.items())


# --- M1-E3: ground segmentation --------------------------------------------------------------------------


def f1(pred, truth):
    tp = (pred & truth).sum()
    return float(2 * tp / max(2 * tp + (pred & ~truth).sum() + (~pred & truth).sum(), 1))


def ground_scene(seed, slope=0.0, kerb=False, sigma=LIDAR_SIGMA):
    rng = np.random.default_rng(seed)
    p, ring, gt = cast(
        (0.0, 0.0, SENSOR_Z),
        default_boxes(kerb=kerb, walls=slope == 0.0),
        slope=slope,
        n_az=2000,
        sigma=sigma,
        rng=rng,
    )
    return p, ring, gt


def far_ground_lethal(seed, variant, cars=False, frames=15, slope=0.0, near=30):
    """Flat street (walls at 15 m, no kerb; parked cars if `cars`, whose footprints +0.6 m are not counted as false): drive 1 m per frame through the whole chain and count
    lethal costmap cells and falsely non-ground points 30-50 m from the final ego pose, |y| < 12 m.
    `near` is the ring's inner range. `slope` (rise per metre along x): the ground is the plane z = slope * x, the ego climbs it, no walls or cars."""
    rng = np.random.default_rng(seed)
    g = VoxelGrid()
    n_ng = n_far = 0
    for i in range(frames):
        zi = slope * i
        p, ring, gt = cast(
            (float(i), 0.0, SENSOR_Z + zi),
            default_boxes(cars=cars, walls=not slope),
            slope=slope,
            n_az=2000,
            sigma=LIDAR_SIGMA,
            rng=rng,
        )
        gm = segment_ground(p - [float(i), 0.0, zi], ring)
        far = (
            gt
            & (np.hypot(p[:, 0] - i, p[:, 1]) > near)
            & (np.hypot(p[:, 0] - i, p[:, 1]) < 50)
            & (np.abs(p[:, 1]) < 12)
        )
        n_far += int(far.sum())
        n_ng += int((far & ~gm).sum())
        ego = np.array([float(i), 0.0, zi])
        g.scroll(ego)
        g.update(p, ego + [0, 0, SENSOR_Z], hit_mask=None if variant == "all_hits" else ~gm)
    # ground height per column from ground-labelled points of the last frame, NaN where there is none
    i0 = g._i0
    gz_sum, gz_n = np.zeros((400, 400)), np.zeros((400, 400))
    ij = np.floor(p[gm][:, :2] / RES).astype(int) - [i0[0], i0[1]]
    ok = ((ij >= 0) & (ij < 400)).all(1)
    np.add.at(gz_sum, (ij[ok, 0], ij[ok, 1]), p[gm][ok, 2])
    np.add.at(gz_n, (ij[ok, 0], ij[ok, 1]), 1)
    gz = np.where(gz_n > 0, gz_sum / np.maximum(gz_n, 1), np.nan)
    cm = build_costmap(
        g, gz, None, np.zeros((400, 400), bool), r_inscribed=1.0, k=3.0, ego_ground_z=slope * (frames - 1)
    )
    H, W = cm.cost.shape
    xs = cm.origin[0] + (np.arange(W) + 0.5) * cm.res - (frames - 1)
    ys = cm.origin[1] + (np.arange(H) + 0.5) * cm.res
    X, Y = np.meshgrid(xs, ys)
    ring_m = (np.hypot(X, Y) > near) & (np.hypot(X, Y) < 50) & (np.abs(Y) < 12)
    legit = np.zeros_like(ring_m)
    Xw = X + (frames - 1)
    for lo, hi in default_boxes(cars=cars, walls=False):
        legit |= (Xw > lo[0] - 0.6) & (Xw < hi[0] + 0.6) & (Y > lo[1] - 0.6) & (Y < hi[1] + 0.6)
    return n_far, n_ng, int(((cm.cost == 254) & ring_m & ~legit).sum()), int(ring_m.sum())


def m1_e3(seeds, plots):
    skipped = [
        KITTI_SKIP.replace("KITTI and SemanticKITTI", "KITTI road labels"),
        (
            "skipped: pypatchworkpp 1.4.1 is not installed (benchmark-only dependency, not added); "
            "the ring test is the only method measured"
        ),
    ]
    seeds = list(seeds)
    flat = [f1(segment_ground(p, r), gt) for p, r, gt in (ground_scene(s) for s in seeds)]
    checks = [
        check(
            "ground F1, flat street with cars and walls",
            f"{np.mean(flat):.3f} (min {np.min(flat):.3f}, {len(flat)} seeds)",
            ">= 0.9",
            np.min(flat) >= 0.9,
        )
    ]
    slopes = {}
    for deg in (3, 5, 10, 15):
        sc = [
            f1(segment_ground(p, r), gt)
            for p, r, gt in (ground_scene(s, slope=math.tan(math.radians(deg))) for s in seeds[:5])
        ]
        slopes[deg] = float(np.mean(sc))
    checks.append(
        check(
            "ground F1 on a uniform slope (3, 5, 10, 15 deg uphill ahead)",
            ", ".join(f"{k} deg {v:.3f}" for k, v in slopes.items()),
            ">= 0.9",
            min(slopes.values()) >= 0.9,
            "BEFORE the F22 fix: FAILED, 3 deg 0.001, 5 deg 0.000, 10 deg 0.000, 15 deg 0.000 (ground seeded only within "
            "0.5 m of the cloud's global lowest point, which on a planar slope is far behind the sensor; 3 deg, 30 m "
            "range: F1 0.04). AFTER: seeded per 20 deg sector from the lowest nearest-ring point",
        )
    )
    t10 = math.tan(math.radians(10))
    before = {
        "all_hits": 37866,
        "no_ground_hits": 37866,
    }  # old ground.py, same scene and seeds 0-9, measured for F22
    for v in ("all_hits", "no_ground_hits"):
        rs = [far_ground_lethal(s, v, False, slope=t10, near=5) for s in seeds[:10]]
        n = sum(r[2] for r in rs)
        checks.append(
            check(
                f"false lethal costmap cells, 5-50 m ring, 10 deg slope, empty street, grid inputs: {v}",
                f"{n} cells over {len(rs)} runs (max {max(r[2] for r in rs)} in one run, ring has {rs[0][3]} cells; "
                f"before the F22 fix {before[v]})",
                "0",
                n == 0,
                ""
                if n == 0
                else "ground points count as hits here; columns without a ground point in the last scan fall back to "
                "the flat ego plane in build_costmap, so far slope ground reads as an obstacle (costmap fallback, not segmentation)",
            )
        )
    kt = []
    for s in seeds[:5]:
        p, r, gt = ground_scene(s, kerb=True)
        top = (np.abs(p[:, 2] - (GROUND_Z0 + 0.15)) < 0.06) & (p[:, 1] > 6.0) & (p[:, 1] < 7.0) & ~gt
        kt.append(float((~segment_ground(p, r))[top].mean()))
    checks.append(info("0.15 m kerb top labelled non-ground (share)", f"{np.mean(kt):.3f}"))
    # the finding: far ground (30-50 m) labelled non-ground, and whether it makes false lethal costmap cells
    far = {}
    for scene_name, cars in (("empty street", False), ("street with 4 parked cars", True)):
        for v in ("all_hits", "no_ground_hits"):
            far[(scene_name, v)] = [far_ground_lethal(s, v, cars) for s in seeds[: min(len(seeds), 10)]]
        rs = far[(scene_name, "all_hits")]
        n_far, n_ng = sum(r[0] for r in rs), sum(r[1] for r in rs)
        checks.append(
            info(
                f"far ground (30-50 m, |y| < 12 m) labelled non-ground, {scene_name}",
                f"{100 * n_ng / max(n_far, 1):.2f} % of {n_far} points",
            )
        )
        for v in ("all_hits", "no_ground_hits"):
            rs = far[(scene_name, v)]
            lethal = [r[2] for r in rs]
            checks.append(
                check(
                    f"false lethal costmap cells, 30-50 m ring, {scene_name}, grid inputs: {v}",
                    f"{sum(lethal)} cells over {len(rs)} runs (max {max(lethal)} in one run, ring has {rs[0][3]} cells)",
                    "0",
                    sum(lethal) == 0,
                    ""
                    if sum(lethal) == 0
                    else "far ground labelled non-ground reaches the grid as height-band hits",
                )
            )
    d = _dir(plots, "M1-E3")
    plt.figure(figsize=(5, 3.5))
    plt.plot([0, *slopes], [np.mean(flat), *slopes.values()], "o-")
    plt.axhline(0.9, c="r", ls="--")
    plt.xlabel("slope, deg")
    plt.ylabel("ground F1")
    plt.savefig(d / "f1_vs_slope.png", dpi=100)
    plt.close()
    return {
        "data": "(a) ray-cast street scene, 32 rings, 2 cm range noise; (c) skipped",
        "checks": checks,
        "skipped": skipped,
        "far_ground": {f"{k[0]} / {k[1]}": v for k, v in far.items()},
        "slope_f1": slopes,
    }


# --- M1-E5: radar dynamic layer against the tracker -----------------------------------------------------


def e5_run(seed, keep_frames=False):
    from hybrid_av.config import load_dataclass
    from hybrid_av.planning.route import RouteBuilder
    from hybrid_av.sim.base import Scenario, ScriptedActor
    from hybrid_av.sim.litesim.actors import ActorManager
    from hybrid_av.tracking.imm import ImmConfig

    route = RouteBuilder.straight(400, 13.89)
    actors = (
        ScriptedActor(
            1, ObjectClass.CAR, "cut_in", {"s0": 40.0, "v": 9.0, "lane": 1, "t_cut": 1.0, "t_lc": 2.0}
        ),
    )
    sc = Scenario("m1e5", seed, route, None, (), 1.0, actors, (), (), 600, 12)
    am, rng, dt = ActorManager(sc, route, np.random.default_rng(seed)), np.random.default_rng(seed + 1), 0.05
    srng = np.random.default_rng(1000 + seed)
    statics = [
        _state(
            900 + i,
            float(srng.uniform(25, 120)),
            float(srng.choice([-1, 1]) * srng.uniform(4, 9)),
            0.0,
            0.0,
            0.0,
            0.0,
        )
        for i in range(30)
    ]
    tr = Tracker(
        TrackerConfig(filter="imm"), [FRONT], load_dataclass(ImmConfig, ROOT / "configs/tracking/imm.yaml")
    )
    objs = am.step(0.0, 0.0, EgoState(0, 0, 0, 0, 12, 0, 0), 0.0)
    first_radar = first_dyn = first_trk = None
    s_tot = s_dyn = 0
    frames = []
    for k in range(120):
        t = k * dt
        e = EgoState(t, 12.0 * t, 0.0, 0.0, 12.0, 0.0, 0.0)
        objs = am.step(t, dt, e, e.x) if k else objs
        car = objs[0]
        dets = [d for d in (_radar(o, e, rng, 0.25) for o in (*objs, *statics)) if d is not None]
        cd = _radar(car, e, rng, 0.0)
        sd = [(o, _radar(o, e, rng, 0.25)) for o in statics]
        dyn = radar_dynamic_cells(dets, {"front": FRONT}, e, (e.x - 40, e.y - 40), RES, (400, 400))
        cx, cy = int((car.x - e.x + 40) / RES), int((car.y - e.y + 40) / RES)
        near = dyn[max(cx - 15, 0) : cx + 16, max(cy - 15, 0) : cy + 16].any()  # within 3 m of the car
        if cd is not None and first_radar is None:
            first_radar = k
        if near and first_dyn is None:
            first_dyn = k
        for o, d in sd:  # share of static returns whose cell is marked dynamic
            if d is not None:
                ij = np.floor((np.array([o.x - e.x + 40, o.y - e.y + 40])) / RES).astype(int)
                if (ij >= 0).all() and (ij < 400).all():
                    s_tot += 1
                    s_dyn += int(dyn[ij[0], ij[1]])
        bs = []
        p = world_to_base(np.array([car.x, car.y]), e) + rng.normal(scale=0.3, size=2)
        if math.hypot(*p) <= 70:
            bs.append(
                Box3D(p[0], p[1], car.z, car.length, car.width, car.height, car.yaw - e.psi, car.cls, 1.0)
            )
        tr.predict(t)
        tr.update_boxes(t, bs, e)
        tr.update_radar(t, dets, e)
        if first_trk is None and any(math.hypot(o.x - car.x, o.y - car.y) < 3 for o in tr.tracks()):
            first_trk = k
        if keep_frames:
            frames.append((e.x, car.x, car.y, dyn.copy(), first_trk is not None))
    return {
        "first_radar": first_radar,
        "first_dyn": first_dyn,
        "first_trk": first_trk,
        "s_tot": s_tot,
        "s_dyn": s_dyn,
        "frames": frames,
    }


def m1_e5(seeds, plots):
    if not HAVE_LIDAR2D or not (ROOT / "src/hybrid_av/sim/litesim/actors.py").exists():
        return {
            "data": "(b) LiteSim",
            "checks": [],
            "skipped": ["skipped: LiteSim actors are absent (X0 task 5)"],
        }
    rs = [e5_run(s, keep_frames=s == 0) for s in seeds]
    ok = [r for r in rs if r["first_dyn"] is not None and r["first_trk"] is not None]
    lead = [r["first_trk"] - r["first_dyn"] for r in ok]
    st, sd = sum(r["s_tot"] for r in rs), sum(r["s_dyn"] for r in rs)
    checks = [
        check(
            "scans between the dynamic layer's first mark and the tracker's first confirmed track",
            f"min {min(lead)} / median {np.median(lead):g} over {len(ok)} of {len(rs)} seeds (first radar return at "
            f"scan {rs[0]['first_radar']}, dynamic mark {rs[0]['first_dyn']}, confirmed track {rs[0]['first_trk']}, seed 0)",
            ">= 1",
            len(ok) == len(rs) and min(lead) >= 1,
        )
        if ok
        else check("lead", "no seed marked and tracked", ">= 1", False),
        check(
            "false dynamic share: static radar returns whose cell is marked dynamic (nominal, ego straight)",
            f"{100 * sd / max(st, 1):.2f} % of {st} returns",
            "< 1 %",
            st > 0 and sd / st < 0.01,
            "gate 3 sigma of the 0.25 m/s Doppler noise (BEFORE the F23 fix: v_min 0.5 m/s = 2 sigma, 4.86 % false dynamic, lead 1 scan)",
        ),
    ]
    d = _dir(plots, "M1-E5")
    fr = rs[0]["frames"]

    def draw(ax, i):
        ex, cx, cy, dyn, trk = fr[i]
        ij = np.argwhere(dyn)
        ax.scatter(ij[:, 0] * RES - 40 + ex, ij[:, 1] * RES - 40, s=14, c="m", label="dynamic cells")
        ax.add_patch(box_poly(cx, cy, 4.5, 1.8, 0, fc="none", ec="r"))
        ax.add_patch(box_poly(ex, 0, 4.5, 1.9, 0, fc="b", alpha=0.4))
        ax.set_xlim(ex - 10, ex + 70)
        ax.set_ylim(-12, 12)
        ax.set_title(f"M1-E5 cut-in, scan {i}: tracker {'confirmed' if trk else 'not yet'}")

    save_video(
        draw,
        len(fr),
        d,
        "cutin_seed0",
        {"start": 0, "critical": rs[0]["first_trk"] or 5, "end": len(fr) - 1}.items(),
        fps=20,
    )
    return {
        "data": "(b) LiteSim cut_in actor, front radar from actor states + 30 static clutter returns, 0.25 m/s "
        "Doppler noise, IMM tracker on 0.3 m box noise; 20 Hz",
        "checks": checks,
        "skipped": [],
        "media": str(d),
        "first_scans": [(r["first_radar"], r["first_dyn"], r["first_trk"]) for r in rs],
    }


# --- M1-E7: fleet alignment under pose noise -------------------------------------------------------------


def e7_trial(seed, level, icp=None):
    """Two vehicles 20 m apart scan the street; vehicle 2's pose carries a `level` m error. `icp` is None, "all" (every point) or "nonground" (segment_ground first). Returns occupancy IoU
    against the cells visible to either vehicle with true poses and noiseless range."""
    rng = np.random.default_rng(seed)
    boxes = default_boxes(features=True)
    poses = [np.array([0.0, 0.0, SENSOR_Z]), np.array([20.0, 0.0, SENSOR_Z])]
    kw = {"n_az": 1500, "n_el": 24, "max_range": 60.0}
    cs = [cast(o, boxes, sigma=LIDAR_SIGMA, rng=rng, **kw) for o in poses]
    scans = [c[0] for c in cs]
    truth = FleetMap()
    for o in poses:
        truth.integrate(0, cast(o, boxes, **kw)[0], o, 0.0)
    ref = truth.crop((10.0, 0.0), 30.0) > 0.4
    fm = FleetMap()
    fm.integrate(1, scans[0], poses[0], 0.0, static=~segment_ground(scans[0] - poses[0], cs[0][1]))
    ang = rng.uniform(0, 2 * np.pi)
    off = level * np.array([np.cos(ang), np.sin(ang), 0.0])
    p2, o2 = scans[1] + off, poses[1] + off  # vehicle 2 believes it is `off` away from where it is
    if icp:
        use = p2 if icp == "all" else p2[~segment_ground(scans[1] - poses[1], cs[1][1])]
        T, _ = fm.align(use, np.eye(4))
        p2, o2 = p2 @ T[:3, :3].T + T[:3, 3], o2 @ T[:3, :3].T + T[:3, 3]
    fm.integrate(2, p2, o2, 0.0)
    occ = fm.crop((10.0, 0.0), 30.0) > 0.4
    return float((occ & ref).sum() / (occ | ref).sum())


def m1_e7(seeds, plots):
    levels = (0.1, 0.3, 1.0)
    modes = (None, "all", "nonground")
    seeds = list(seeds)
    iou0 = np.mean([e7_trial_perfect(s) for s in seeds])
    res = {lv: {k: float(np.mean([e7_trial(s, lv, k) for s in seeds])) for k in modes} for lv in levels}
    drop = lambda lv, k: 100 * (iou0 - res[lv][k])
    checks = [
        check(
            "IoU drop with ICP on non-ground points at 0.3 m pose noise (points; IoU of true poses minus IoU)",
            f"{drop(0.3, 'nonground'):.2f} points (IoU {res[0.3]['nonground']:.3f} vs {iou0:.3f} with true poses)",
            "< 5",
            drop(0.3, "nonground") < 5,
            "synthetic stand-in for KITTI (c), which is absent; the non-ground choice was fixed before its "
            "result was seen, after ICP on all points drifted along the ground plane",
        )
    ]
    z = {k: float(np.mean([e7_trial(s, 0.0, k) for s in seeds])) for k in modes[1:]}
    checks.append(
        info(
            "IoU drop with NO pose noise, ICP all points / ICP non-ground (the ICP's own error; points)",
            " / ".join(f"{100 * (iou0 - v):.2f}" for v in z.values()),
            "point-to-plane ICP (x, y, yaw) on raw non-ground points with PCA normals; the earlier point-to-point "
            "ICP on 0.2 m cell centres scored 35.70 / 21.48 points",
        )
    )
    for lv in levels:
        checks.append(
            info(
                f"IoU drop at {lv} m noise: no ICP / ICP all points / ICP non-ground (points)",
                " / ".join(f"{drop(lv, k):.2f}" for k in modes),
            )
        )
    d = _dir(plots, "M1-E7")
    plt.figure(figsize=(5, 3.5))
    for k, lab in zip(modes, ("no ICP", "ICP all points", "ICP non-ground"), strict=True):
        plt.plot(levels, [drop(lv, k) for lv in levels], "o-", label=lab)
    plt.axhline(5, c="r", ls="--")
    plt.xlabel("pose noise, m")
    plt.ylabel("IoU drop, points")
    plt.legend()
    plt.savefig(d / "iou_drop.png", dpi=100)
    plt.close()
    return {
        "data": "(a) two vehicles 20 m apart on a synthetic street with buildings, 24 rings, 2 cm range noise, mean "
        f"over {len(seeds)} seeds; (c) KITTI split skipped",
        "checks": checks,
        "skipped": [KITTI_SKIP],
        "noise_levels_m": list(levels),
        "iou_true_poses": float(iou0),
        "iou": {str(k): {str(m): v for m, v in r.items()} for k, r in res.items()},
    }


def e7_trial_perfect(seed):
    return e7_trial(seed, 0.0)


# --- M1-E8 / E9: occluded pedestrian, fleet car ----------------------------------------------------------

PED_X, V_EGO, D_LOOK, A_AEB, DT = 60.0, 10.0, 30.0, 8.0, 0.1
TRUCK = ObjectState(
    10,
    ObjectClass.TRUCK if hasattr(ObjectClass, "TRUCK") else ObjectClass.CAR,
    PED_X - 6.5,
    -4.0,
    1.5,
    0.0,
    10.0,
    2.4,
    3.0,
    0.0,
    0.0,
)
FLEET_XY = (PED_X + 10.0, 3.5)


class _View:
    """What build_costmap reads from a grid: log-odds, window origin and resolution."""

    def __init__(self, L, i0, res):
        self._L, self._i0, self.res = L, i0, res

    def log_odds(self):
        return self._L


def ped_state(t, t_walk):
    y = -3.6 + (1.6 * (t - t_walk) if t >= t_walk else 0.0)
    return ObjectState(
        20,
        ObjectClass.PEDESTRIAN,
        PED_X,
        y,
        0.85,
        math.pi / 2,
        0.5,
        0.5,
        1.7,
        0.0,
        1.6 if t >= t_walk else 0.0,
    )


def e8_run(use_fleet, delay=0.0, loss=0.0, seed=0, record=False):
    """Ego drives at 10 m/s. The pedestrian waits at the kerb in front of a parked truck and walks out when the ego's
    TTC to it drops below 2 s. AEB (8 m/s^2) starts when the pedestrian is in the ego's costmap (a lethal cell within
    1 m of it) and nearer than D_LOOK. The planner and the prediction are not simulated: this isolates what the
    ego's map knows, and the trigger rule is ours (the plan's 5 m is a starting guess)."""
    g, fm = VoxelGrid(), FleetMap(loss=loss, seed=seed)
    queue, x, v, t_walk, t_brake, trig_gap, collided, frames = [], 0.0, V_EGO, None, None, None, False, []
    fleet = EgoState(0.0, *FLEET_XY, math.pi, 0, 0, 0)
    for k in range(200):
        t = k * DT
        if t_walk is None and (PED_X - x) / max(v, 0.1) < 2.0:
            t_walk = t
        ped = ped_state(t, t_walk if t_walk is not None else 1e9)
        world = [
            TRUCK,
            ped,
            ObjectState(30, ObjectClass.CAR, *FLEET_XY, 0.75, math.pi, 4.5, 1.9, 1.5, 0.0, 0.0),
        ]
        ego = EgoState(t, x, 0.0, 0.0, v, 0.0, 0.0)
        pts, _ = lidar2d(ego, world, n_rays=1440, mount_z=SENSOR_Z)
        g.scroll((x, 0.0, 0.0))
        g.update(np.c_[pts[:, :2] + [x, 0.0], pts[:, 2] + SENSOR_Z], np.array([x, 0.0, SENSOR_Z]))
        if use_fleet:
            fp, _ = lidar2d(fleet, world[:2], n_rays=1440, mount_z=SENSOR_Z)
            c, sn = math.cos(fleet.psi), math.sin(fleet.psi)  # sensor frame to world
            fw = np.c_[c * fp[:, 0] - sn * fp[:, 1] + FLEET_XY[0], sn * fp[:, 0] + c * fp[:, 1] + FLEET_XY[1]]
            queue.append((t, np.c_[fw, fp[:, 2] + SENSOR_Z]))
            while queue and queue[0][0] + delay <= t + 1e-9:
                ts, q = queue.pop(0)
                fm.integrate(1, q, np.array([*FLEET_XY, SENSOR_Z]), ts)
        if t_brake is None:
            L = g.log_odds()
            if use_fleet:
                L = fill_unknown(L, fm.crop((x, 0.0), 40.0))
            cm = build_costmap(
                _View(L, g._i0, RES),
                np.full((400, 400), np.nan),
                None,
                np.zeros((400, 400), bool),
                r_inscribed=1.0,
                k=3.0,
            )
            r, c = int((ped.y - cm.origin[1]) / RES), int((ped.x - cm.origin[0]) / RES)
            known = bool((cm.cost[max(r - 5, 0) : r + 6, max(c - 5, 0) : c + 6] == 254).any())
            if known and PED_X - x <= D_LOOK:
                t_brake, trig_gap = t, PED_X - x - 2.25
        if record:
            frames.append(
                (
                    x,
                    ped.y,
                    t_brake is not None,
                    (g.log_odds() if not use_fleet else L).copy() if k % 2 == 0 else None,
                )
            )
        if abs(PED_X - x) < 2.25 + 0.25 and abs(ped.y) < 0.95 + 0.25:
            collided = True
            break
        v = max(v - A_AEB * DT, 0.0) if t_brake is not None else V_EGO
        x += v * DT
        if v == 0.0 or x > PED_X + 5:
            break
    return {
        "trigger_gap_m": trig_gap,
        "collision": collided,
        "stopped_gap_m": PED_X - x - 2.25,
        "frames": frames,
    }


def m1_e8(seeds, plots):
    if not (HAVE_LIDAR2D and HAVE_OCCLUSION):
        why = "sim/litesim/lidar2d.py" if not HAVE_LIDAR2D else "sim/litesim/occlusion.py (X7 A2)"
        return {"data": "(b) LiteSim", "checks": [], "skipped": [f"skipped: {why} is absent"]}
    own, fl = e8_run(False, record=True), e8_run(True, record=True)
    gain = None if own["trigger_gap_m"] is None else (fl["trigger_gap_m"] or 0) - own["trigger_gap_m"]
    checks = [
        check(
            "ego reaction distance gain with the fleet car (gap to the pedestrian at AEB trigger, m)",
            f"{gain:.1f} m earlier (own sensors {own['trigger_gap_m']:.1f} m, with fleet {fl['trigger_gap_m']:.1f} m)"
            if gain is not None and fl["trigger_gap_m"] is not None
            else "own sensors never saw the pedestrian",
            "> 5 m (starting guess)",
            gain is not None and gain > 5,
            "the trigger rule (pedestrian in the costmap within 30 m) is ours",
        ),
        info(
            "AEB outcome, own sensors only",
            f"collision {own['collision']}, final gap {own['stopped_gap_m']:.1f} m",
        ),
        info(
            "AEB outcome, with fleet car",
            f"collision {fl['collision']}, final gap {fl['stopped_gap_m']:.1f} m",
        ),
    ]
    d = _dir(plots, "M1-E8")
    for name, r in (("own_only", own), ("with_fleet", fl)):
        fr = r["frames"]
        i_trig = next((i for i, f in enumerate(fr) if f[2]), len(fr) // 2)

        def draw(ax, i, fr=fr, name=name):
            x, py, braking, L = fr[i - i % 2]
            if L is not None:
                occ = (L > 0.4).any(2)
                i0 = x - 40
                ax.imshow(occ.T, origin="lower", extent=(i0, i0 + 80, -40, 40), cmap="gray_r", vmin=0, vmax=1)
            ax.add_patch(box_poly(TRUCK.x, TRUCK.y, 10, 2.4, 0, fc="brown", alpha=0.5))
            ax.add_patch(box_poly(x, 0, 4.5, 1.9, 0, fc="r" if braking else "b", alpha=0.6))
            ax.plot([PED_X], [py], "go", ms=6)
            ax.plot([FLEET_XY[0]], [FLEET_XY[1]], "ms")
            ax.set_xlim(x - 10, x + 40)
            ax.set_ylim(-10, 10)
            ax.set_title(f"M1-E8 {name}: ego x={x:.1f} m ({'AEB' if braking else 'cruise'})")

        save_video(draw, len(fr), d, name, {"start": 0, "critical": i_trig, "end": len(fr) - 1}.items())
    return {
        "data": "(b) LiteSim lidar2d, 1440 rays, 3 slabs; truck 10 x 2.4 m at the kerb, pedestrian 1.6 m/s, "
        "static fleet car on the far kerb; occlusion.visible not needed (lidar2d ray-casts occlusion itself)",
        "checks": checks,
        "skipped": [],
        "media": str(d),
        "own": {k: v for k, v in own.items() if k != "frames"},
        "fleet": {k: v for k, v in fl.items() if k != "frames"},
    }


def m1_e9(seeds, plots):
    if not (HAVE_LIDAR2D and HAVE_OCCLUSION):
        return {
            "data": "(b) LiteSim",
            "checks": [],
            "skipped": ["skipped: LiteSim lidar2d or occlusion absent"],
        }
    delays = (0.0, 0.1, 0.5, 1.0, 2.0, 4.0)
    own = e8_run(False)
    rows = {}
    for dl in delays:
        rs = [e8_run(True, delay=dl, loss=0.1, seed=s) for s in list(seeds)[:10]]
        gaps = [(r["trigger_gap_m"] if r["trigger_gap_m"] is not None else np.nan) for r in rs]
        rows[dl] = (
            float(np.nanmean(gaps)) - own["trigger_gap_m"],
            float(np.mean([r["collision"] for r in rs])),
        )
    checks = [
        info(
            f"benefit vs delay (mean over {len(list(seeds)[:10])} loss seeds, 10 % scan loss)",
            "; ".join(
                f"{int(dl * 1000)} ms: +{g:.1f} m, collisions {100 * c:.0f} %" for dl, (g, c) in rows.items()
            ),
        )
    ]
    d = _dir(plots, "M1-E9")
    plt.figure(figsize=(5, 3.5))
    plt.plot([dl * 1000 for dl in delays], [rows[dl][0] for dl in delays], "o-")
    plt.axhline(5, c="r", ls="--")
    plt.xlabel("fleet delay, ms")
    plt.ylabel("reaction distance gain, m")
    plt.savefig(d / "benefit_vs_delay.png", dpi=100)
    plt.close()
    return {
        "data": "(b) M1-E8 scenario with delay and 10 % scan loss",
        "checks": checks,
        "skipped": [],
        "curve": {str(k): v for k, v in rows.items()},
        "note": "the pedestrian waits still before it walks, so a "
        "stale fleet map costs little until the delay approaches the time the ego needs to reach D_LOOK",
    }


# --- driver ----------------------------------------------------------------------------------------------

EXPERIMENTS = {
    "M1-E1": (m1_e1, "Voxel grid update time", "p99 update < 50 ms on the Mac with 0.2 m downsampling"),
    "M1-E2": (
        m1_e2,
        "Ghosts behind moving objects, polar vs exact free space",
        "ghosts < 2 % of swept cells after 1 s; polar vs exact IoU >= 0.9",
    ),
    "M1-E3": (m1_e3, "Ground segmentation", "ground F1 >= 0.9 on flat and on 3-15 deg slopes (F22)"),
    "M1-E5": (
        m1_e5,
        "Radar dynamic layer",
        ">= 1 scan earlier than the tracker; false dynamic cells < 1 % nominal",
    ),
    "M1-E7": (m1_e7, "Fleet alignment under pose noise", "IoU drop < 5 points with ICP at 0.3 m"),
    "M1-E8": (
        m1_e8,
        "Occluded pedestrian, fleet car",
        "ego reacts > 5 m earlier (starting guess); AEB trigger",
    ),
    "M1-E9": (m1_e9, "Fleet benefit versus delay and loss", "curve reported"),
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
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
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
    if "load_avg" in res:
        lines += [
            f"Load average (1/5/15 min) after the run: {res['load_avg']} (before: {res.get('load_avg_before')})",
            "",
        ]
    for s in res.get("skipped", []):
        lines.append(f"Skipped: {s}")
    if res.get("skipped"):
        lines.append("")
    lines += ["| Check | Measured | Pass bar | Outcome |", "|---|---|---|---|"]
    for c in res["checks"]:
        lines.append(
            f"| {c['name']} | {c['value']}{' (' + c['note'] + ')' if c['note'] else ''} | {c['bar']} | {c['outcome']} |"
        )
    if "timing" in res:
        lines += ["", "| Timing (ms) | p50 | p99 | max | frames |", "|---|---|---|---|---|"]
        lines += [
            f"| {k} | {v['p50']:.1f} | {v['p99']:.1f} | {v['max']:.1f} | {v['n']} |"
            for k, v in res["timing"].items()
        ]
    if "iou" in res:
        lines += [
            "",
            "| Pose noise (m) | IoU without ICP | IoU, ICP all points | IoU, ICP non-ground |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {k} | {v['None']:.3f} | {v['all']:.3f} | {v['nonground']:.3f} |"
            for k, v in res["iou"].items()
        ]
    for k in ("decision", "note", "media"):
        if k in res:
            lines += ["", f"{k.capitalize()}: {res[k]}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--out", type=Path, default=ROOT / "results/x3/mapping")
    ap.add_argument("--plots", type=Path, default=ROOT / "runs/videos/x3_a23")
    ap.add_argument("--seeds", default="0:20", help="lo:hi")
    ap.add_argument("--frames", type=int, default=200, help="M1-E1 frames per mode")
    a = ap.parse_args(argv)
    lo, hi = map(int, a.seeds.split(":"))
    fn, title, bar = EXPERIMENTS[a.exp]
    res = fn(range(lo, hi), a.plots, **({"frames": a.frames} if a.exp == "M1-E1" else {}))
    res["exp"], res["title"], res["bar"] = a.exp, title, bar
    gated = [c for c in res["checks"] if c["outcome"] != "REPORTED"]
    res["verdict"] = (
        "skipped"
        if not res["checks"]
        else "pass"
        if gated and all(c["outcome"] == PASSED for c in gated)
        else "fail"
        if gated
        else "reported"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.exp}.json").write_text(json.dumps(_jsonable(res), indent=1))
    (a.out / f"{a.exp}.md").write_text(render_md(a.exp, title, bar, res))
    print(render_md(a.exp, title, bar, res))
    return res


if __name__ == "__main__":
    main()
