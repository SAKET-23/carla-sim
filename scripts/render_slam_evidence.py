"""Render a 1920x1080 3D evidence video for SLAM runs (evidence-recording.md L4 / L4c). Needs ffmpeg and the `viz3d` extra.

  render_slam_evidence.py --scans DIR/velodyne --gt gt.tum --run KISS-SLAM=RUNDIR [--run NAME=DIR ...]
      [--images DIR/image_2 --calib DIR/calib.txt] --out DIR [--every 2]

RUNDIR is a slam_benchmark.py output (traj.tum, metrics.json, optional extra.json). One run -> L4 layout, two -> L4c 2x2.
Writes full.mp4 (compare.mp4 for two runs), highlight.mp4 (<= 60 s), frames/{start,worst,end}.png, metrics.json.
Scans are KITTI .bin files; the first --run is the one the virtual camera follows. The map is rebuilt from scans and the final
(loop-closed) estimated poses, so for KISS-SLAM the early map already shows the corrected geometry.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_video import ffmpeg_cmd

from hybrid_av.eval import ate

W, H = 1920, 1080
BAR_PCT = 1.0  # RPE bar, % per 100 m: twice the KISS-ICP paper's 0.50 % average on KITTI
BUDGET_MS = 100.0  # one LiDAR sweep at 10 Hz
ERR_LO, ERR_HI = 0.5, 2.0  # route colouring: green below, red above (m)
ORANGE, BLACK, GREY = (255, 140, 0), (0, 0, 0), (150, 150, 150)
COLORS = [(230, 110, 0), (30, 110, 220)]


def _font(size: int):
    return ImageFont.load_default(size=size)


# ---------- pure helpers (unit tested) ----------


def project_lidar(pts, tr, p2, shape):
    """LiDAR points -> pixels with KITTI calib (tr 3x4 lidar->cam0, p2 3x4 cam0->image_2). Returns uv, depth, in-view mask."""
    cam = pts @ tr[:, :3].T + tr[:, 3]
    px = np.c_[cam, np.ones(len(cam))] @ p2.T
    z = px[:, 2]
    uv = px[:, :2] / np.where(z > 0, z, 1)[:, None]
    keep = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    return uv[keep], z[keep], keep


def ramp(v, stops):
    """Piecewise-linear colour ramp: v in [0, 1], stops = [(pos, (r, g, b)), ...] -> (N, 3) uint8."""
    v = np.clip(np.asarray(v, float), 0, 1)
    pos = [s[0] for s in stops]
    return np.stack([np.interp(v, pos, [s[1][c] for s in stops]) for c in range(3)], -1).astype(np.uint8)


ERR_STOPS = [(0, (40, 180, 60)), (0.5, (240, 200, 30)), (1, (220, 40, 40))]
DEPTH_STOPS = [(0, (255, 60, 60)), (0.3, (255, 220, 40)), (0.6, (40, 220, 120)), (1, (60, 120, 255))]
HEIGHT_STOPS = [(0, (60, 70, 150)), (0.5, (60, 170, 160)), (1, (230, 200, 60))]


def error_color(err, lo=ERR_LO, hi=ERR_HI):
    return ramp((np.asarray(err, float) - lo) / (hi - lo), ERR_STOPS)


def pair_errors(est, gt):
    """Indices of the estimate rows that have a ground-truth stamp, and their position error (m) to it."""
    i, j = ate.associate(est[:, 0], gt[:, 0])
    return i, np.linalg.norm(est[i, 1:4] - gt[j, 1:4], axis=1)


def running_ate(err):
    return np.sqrt(np.cumsum(np.asarray(err) ** 2) / np.arange(1, len(err) + 1))


def layout(name, n_methods=1):
    """Pane rectangles (x, y, w, h) tiling 1920x1080."""
    if name == "single":
        return {"view3d": (0, 0, 1280, 720), "camera": (1280, 0, 640, 360), "route": (1280, 360, 640, 360),
                "strip": (0, 720, 1280, 360), "stats": (1280, 720, 640, 360)}  # fmt: skip
    assert n_methods == 2, "L4c is implemented for two methods"
    return {"view3d0": (0, 0, 960, 540), "view3d1": (960, 0, 960, 540), "strip": (0, 540, 960, 540),
            "stats": (960, 540, 960, 540)}  # fmt: skip


def frame_plan(n_scans, every=2, orbit_frames=90):
    """(scan index, orbit angle deg or None) per video frame: every Nth scan, then a full orbit of the finished map."""
    ks = sorted(set(range(0, n_scans, every)) | {n_scans - 1})
    return [(k, None) for k in ks] + [
        (n_scans - 1, 360.0 * (i + 1) / orbit_frames) for i in range(orbit_frames)
    ]


def highlight_frames(plan, worst_k, closure_k, every=2):
    """Frame indices of the <= 60 s cut: start, worst-error window, a loop closure (if any), the orbit."""
    scan = [i for i, (_, a) in enumerate(plan) if a is None]
    near = lambda k: [i for i in scan if abs(plan[i][0] - k) <= 40 * every]
    sel = near(0) + near(worst_k) + (near(closure_k) if closure_k is not None else [])
    return sorted(set(sel)) + [i for i, (_, a) in enumerate(plan) if a is not None]


def voxel_first(pts_per_scan, voxel):
    """Concatenate world-frame scans keeping the first point of each voxel. Returns points, scan index of each, prefix count per scan."""
    allk = np.floor(np.concatenate(pts_per_scan) / voxel).astype(np.int64)
    allk -= allk.min(0)
    mx = allk.max(0) + 1
    flat = (allk[:, 0] * mx[1] + allk[:, 1]) * mx[2] + allk[:, 2]
    _, first = np.unique(flat, return_index=True)  # first occurrence = earliest scan
    first.sort()
    pts = np.concatenate(pts_per_scan)[first]
    sid = np.repeat(np.arange(len(pts_per_scan)), [len(p) for p in pts_per_scan])[first]
    return pts, sid, np.searchsorted(sid, np.arange(1, len(pts_per_scan) + 1))


# ---------- data ----------


def read_kitti_calib(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = np.array(v.split(), float)
    return d["Tr"].reshape(3, 4), d["P2"].reshape(3, 4)


def to_mats(tum):
    T = np.tile(np.eye(4), (len(tum), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(tum[:, 4:8]).as_matrix()
    T[:, :3, 3] = tum[:, 1:4]
    return T


class Method:
    """One estimate: poses, errors, metrics and the display map."""

    def __init__(self, name, run, gt, scan_files, voxel, color):
        self.name, self.color = name, color
        self.est = np.loadtxt(Path(run) / "traj.tum", ndmin=2)
        self.metrics = json.loads((Path(run) / "metrics.json").read_text())
        ex = Path(run) / "extra.json"
        self.closure_scans = json.loads(ex.read_text()).get("closure_scan_idx", []) if ex.exists() else []
        self.idx, self.err = pair_errors(self.est, gt)
        assert len(self.idx) == len(self.est) == len(scan_files), (
            "every scan needs an estimate with a GT stamp"
        )
        self.run_ate = running_ate(self.err)
        assert abs(self.run_ate[-1] - self.metrics["ate_unaligned"]) < 1e-6, (
            "on-screen ATE differs from metrics.json"
        )
        self.poses = to_mats(self.est)
        self.dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.est[:, 1:4], axis=0), axis=1))]
        self.world_scans = []
        for f, T in zip(scan_files, self.poses, strict=True):
            p = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(float)
            self.world_scans.append(p @ T[:3, :3].T + T[:3, 3])
        self.pts, _, self.count = voxel_first(self.world_scans, voxel)
        lo, hi = np.percentile(self.pts[:, 2], [2, 98])
        self.map_rgb = ramp((self.pts[:, 2] - lo) / (hi - lo), HEIGHT_STOPS)
        self.passed = self.metrics["rpe_trans_pct"] <= BAR_PCT

    def verdict(self):
        return ("PASSED", (30, 150, 60)) if self.passed else ("FAILED", (200, 40, 40))


# ---------- panes ----------


class View3D:
    """Offscreen PyVista view (Open3D's offscreen renderer is not supported on macOS)."""

    def __init__(self, w, h):
        import pyvista as pv

        self.pv = pv
        self.pl = pv.Plotter(off_screen=True, window_size=(w, h))
        self.pl.set_background((235, 238, 242))

    def draw(self, m, gt_xyz, k, cam):
        pv, pl = self.pv, self.pl
        n = m.count[k]
        pl.add_mesh(pv.PolyData(m.pts[:n]), scalars=m.map_rgb[:n], rgb=True, point_size=3, name="map")
        pl.add_mesh(pv.PolyData(m.world_scans[k][::6]), color=(230, 0, 120), point_size=3, name="scan")
        pl.add_mesh(pv.lines_from_points(m.est[: max(k, 1) + 1, 1:4]), color=ORANGE, line_width=5, name="est")
        pl.add_mesh(pv.lines_from_points(gt_xyz), color=BLACK, line_width=3, name="gt")
        T = m.poses[k]  # ego frustum: a small pyramid ahead of the sensor
        c = (
            np.array([[0, 0, 0], [3, 1.5, 1], [3, -1.5, 1], [3, -1.5, -1], [3, 1.5, -1]]) @ T[:3, :3].T
            + T[:3, 3]
        )
        segs = c[[0, 1, 2, 0, 3, 4, 0, 1, 4, 0, 2, 3]]
        pl.add_mesh(pv.lines_from_points(segs), color=(230, 0, 120), line_width=3, name="frustum")
        pl.camera_position = cam
        return Image.fromarray(pl.screenshot(return_img=True))


def follow_camera(pos, k, back=30.0, up=20.0, look=12.0):
    """Virtual camera behind and above the ego; heading from a 20-scan window of the path so it does not jitter."""
    d = pos[min(k + 10, len(pos) - 1)] - pos[max(k - 10, 0)]
    d[2] = 0
    d = d / (np.linalg.norm(d) or 1.0)
    p = pos[k]
    return [tuple(p - back * d + [0, 0, up]), tuple(p + look * d), (0, 0, 1)]


def orbit_camera(pts, angle_deg):
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, 0.9 * np.linalg.norm(hi[:2] - lo[:2])
    a = np.radians(angle_deg)
    return [(c[0] + r * np.cos(a), c[1] + r * np.sin(a), c[2] + 0.8 * r), tuple(c), (0, 0, 1)]


def pane(w, h, title, right=""):
    img = Image.new("RGB", (w, h), (250, 250, 250))
    d = ImageDraw.Draw(img)
    title_bar(d, title, w, right)
    d.rectangle([0, 0, w - 1, h - 1], outline=(60, 60, 60))
    return img, d


def title_bar(d, text, w, right=""):
    d.rectangle([0, 0, w, 30], fill=(25, 25, 30))
    d.text((10, 4), text, fill="white", font=_font(20))
    if right:
        d.text((w - 10, 4), right, fill=(255, 220, 120), font=_font(20), anchor="ra")


def camera_pane(w, h, image_file, scan_file, calib, k, n):
    img, d = pane(w, h, "Camera image_2 + LiDAR (colour = depth)", f"frame {k}/{n - 1}")
    if image_file is None:
        d.text((w // 2, h // 2), "no camera images", fill="black", font=_font(24), anchor="mm")
        return img
    im = Image.open(image_file).convert("RGB")
    uv, depth, _ = project_lidar(
        np.fromfile(scan_file, np.float32).reshape(-1, 4)[:, :3].astype(float), *calib, (im.height, im.width)
    )
    px = np.asarray(im).copy()
    col = ramp((np.clip(depth, 3, 40) - 3) / 37, DEPTH_STOPS)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            px[
                np.clip(uv[:, 1].astype(int) + dy, 0, im.height - 1),
                np.clip(uv[:, 0].astype(int) + dx, 0, im.width - 1),
            ] = col
    hh = int(im.height * w / im.width)
    img.paste(Image.fromarray(px).resize((w, hh)), (0, 36 + (h - 80 - hh) // 2))
    for i, (v, lab) in enumerate([(0.0, "3 m"), (0.3, "14 m"), (0.6, "25 m"), (1.0, "40 m")]):
        d.rectangle([20 + i * 90, h - 30, 36 + i * 90, h - 14], fill=tuple(ramp([v], DEPTH_STOPS)[0]))
        d.text((42 + i * 90, h - 31), lab, fill="black", font=_font(16))
    return img


def route_pane(w, h, m, gt_xyz, k):
    img, d = pane(w, h, "Route map: GT grey, estimate coloured by error", f"frame {k}/{len(m.est) - 1}")
    allxy = np.vstack([gt_xyz[:, :2], m.est[:, 1:3]])
    lo, hi = allxy.min(0), allxy.max(0)
    box = (24, 44, w - 24, h - 64)
    s = min((box[2] - box[0]) / (hi[0] - lo[0]), (box[3] - box[1]) / (hi[1] - lo[1]))
    to = lambda xy: [(box[0] + (x - lo[0]) * s, box[3] - (y - lo[1]) * s) for x, y in xy]
    d.line(to(gt_xyz[:, :2]), fill=GREY, width=7)
    col = error_color(m.err)
    pts = to(m.est[:, 1:3])
    for i in range(k):
        d.line([pts[i], pts[i + 1]], fill=tuple(int(c) for c in col[i]), width=4)
    d.ellipse(
        [pts[k][0] - 7, pts[k][1] - 7, pts[k][0] + 7, pts[k][1] + 7], fill=(20, 20, 200), outline="white"
    )
    for c in m.closure_scans:
        if c <= k:
            x, y = pts[c]
            d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(200, 0, 200), width=4)
    cells = {(int(x // 10), int(y // 10)) for x, y in m.est[: k + 1, 1:3]}
    d.text(
        (10, h - 56),
        f"area covered {len(cells) * 100} m2 (10 m cells)  closures {sum(c <= k for c in m.closure_scans)}",
        fill="black",
        font=_font(17),
    )
    for i, (v, lab) in enumerate(
        [(ERR_LO, f"<{ERR_LO} m"), ((ERR_LO + ERR_HI) / 2, "1.25 m"), (ERR_HI, f">{ERR_HI} m")]
    ):
        d.rectangle([10 + i * 110, h - 26, 26 + i * 110, h - 10], fill=tuple(error_color([v])[0]))
        d.text((32 + i * 110, h - 27), lab, fill="black", font=_font(16))
    d.text((w - 10, h - 27), "magenta ring = loop closure", fill=(160, 0, 160), font=_font(16), anchor="ra")
    return img


def strip_pane(w, h, methods, k, title="Position error vs bar (1 % of distance travelled)"):
    img, d = pane(w, h, title, f"frame {k}/{len(methods[0].est) - 1}")
    L, R, T, B = 70, 20, 72, 34
    n = len(methods[0].est)
    ymax = max(m.err.max() for m in methods) * 1.5  # the bar line is clipped at the top
    X = lambda i: L + (w - L - R) * i / (n - 1)
    Y = lambda e: h - B - (h - T - B) * e / ymax
    d.rectangle([L, T, w - R, h - B], outline=(120, 120, 120))
    for j in range(5):
        v = ymax * j / 4
        d.line([(L, Y(v)), (w - R, Y(v))], fill=(225, 225, 225))
        d.text((L - 6, Y(v)), f"{v:.1f}", fill="black", font=_font(16), anchor="rm")
    d.text((8, T + 30), "metres", fill="black", font=_font(16))
    d.text((w - R, h - 6), "scan index", fill="black", font=_font(16), anchor="rb")
    for m in methods:
        d.line(
            [(X(i), Y(min(BAR_PCT / 100 * m.dist[i], ymax))) for i in range(0, n, 4)],
            fill=(200, 40, 40),
            width=2,
        )
        d.line([(X(i), Y(m.err[i])) for i in range(k + 1)], fill=m.color, width=3)
        for c in m.closure_scans:
            d.line([(X(c), T), (X(c), h - B)], fill=(200, 0, 200), width=1)
    d.line([(X(k), T), (X(k), h - B)], fill=(0, 0, 0), width=2)
    x = L + 10
    for m in methods:
        d.rectangle([x, 42, x + 22, 52], fill=m.color)
        d.text((x + 28, 37), f"{m.name} error", fill="black", font=_font(17))
        x += 210
    d.line([(x, 47), (x + 24, 47)], fill=(200, 40, 40), width=3)
    d.text((x + 30, 37), f"bar: {BAR_PCT:.0f} % of distance", fill=(200, 40, 40), font=_font(17))
    return img


def stats_pane(w, h, methods, k, n):
    img, d = pane(w, h, "Numbers (same code as metrics.json)", f"frame {k}/{n - 1}")
    cw = (w - 20) // len(methods)
    for c, m in enumerate(methods):
        x, y = 12 + c * cw, 44
        d.text((x, y), m.name, fill=m.color, font=_font(26))
        rows = [
            f"error now {m.err[k]:.2f} m",
            f"running ATE {m.run_ate[k]:.2f} m (final {m.metrics['ate_unaligned']:.2f})",
            f"distance {m.dist[k]:.0f} m   drift {100 * m.err[k] / max(m.dist[k], 1):.2f} %",
            f"RPE {m.metrics['rpe_trans_pct']:.2f} %/100 m (bar {BAR_PCT:.1f})",
            f"{m.metrics['ms_per_scan']:.1f} ms/scan (budget {BUDGET_MS:.0f})",
            f"map points {m.count[k]:,}",
            f"loop closures so far {sum(c_ <= k for c_ in m.closure_scans)}",
        ]
        for i, t in enumerate(rows):
            d.text(
                (x, y + 36 + i * 28),
                t,
                fill=(200, 40, 40) if i == 3 and not m.passed else "black",
                font=_font(21),
            )
        v, col = m.verdict()
        d.rounded_rectangle([x, h - 62, x + 150, h - 18], 8, fill=col)
        d.text((x + 75, h - 40), v, fill="white", font=_font(25), anchor="mm")
    return img


def label3d(im, m, k, n, extra=""):
    d = ImageDraw.Draw(im)
    title_bar(
        d,
        f"3D view: {m.name}  map by height, scan magenta, estimate orange, GT black",
        im.width,
        f"frame {k}/{n - 1} {extra}",
    )
    v, col = m.verdict()
    d.rounded_rectangle([10, im.height - 50, 330, im.height - 10], 8, fill=col)
    d.text((170, im.height - 30), f"ATE {m.run_ate[k]:.2f} m  {v}", fill="white", font=_font(24), anchor="mm")
    return im


# ---------- driver ----------


def compose(rects, panes):
    img = Image.new("RGB", (W, H), "white")
    for name, im in panes.items():
        x, y, w, h = rects[name]
        assert im.size == (w, h), (name, im.size)
        img.paste(im, (x, y))
    return img


def encode(frames_dir, out, crf="32"):
    cmd = ffmpeg_cmd(str(frames_dir / "%06d.jpg"), 10, out)
    cmd[cmd.index("23")] = crf
    subprocess.run(cmd, check=True)


def render(a):
    t0 = time.time()
    gt = np.loadtxt(a.gt, ndmin=2)
    scans = sorted(Path(a.scans).glob("*.bin"))
    images = sorted(p for p in Path(a.images).iterdir() if p.suffix in (".png", ".jpg")) if a.images else None
    calib = read_kitti_calib(a.calib) if a.calib else None
    methods = [
        Method(n, d, gt, scans, a.voxel, COLORS[i]) for i, (n, d) in enumerate(x.split("=", 1) for x in a.run)
    ]
    n, compare = len(scans), len(methods) == 2
    rects = layout("compare" if compare else "single", len(methods))
    plan = frame_plan(n, a.every, a.orbit_frames)
    m0 = methods[0]
    worst_k = int(np.argmax(m0.err))
    closure_k = m0.closure_scans[0] if m0.closure_scans else None
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    gt_xyz = gt[:, 1:4]
    size = (960, 540) if compare else (1280, 720)
    views = [View3D(*size) for _ in methods]
    keys = {"start": 0, "worst": (worst_k // a.every) * a.every, "end": n - 1}  # scans that are rendered
    tmp = Path(tempfile.mkdtemp(prefix="slam_ev_"))
    for fi, (k, ang) in enumerate(plan):
        cam = orbit_camera(m0.pts, ang) if ang is not None else follow_camera(m0.est[:, 1:4], k)
        v3 = [
            label3d(v.draw(m, gt_xyz, k, cam), m, k, n, "orbit" if ang else "")
            for v, m in zip(views, methods, strict=True)
        ]
        if compare:
            panes = {
                "view3d0": v3[0],
                "view3d1": v3[1],
                "strip": strip_pane(960, 540, methods, k, "Position error vs bar"),
                "stats": stats_pane(960, 540, methods, k, n),
            }
        else:
            cam_pane = camera_pane(640, 360, images[k] if images else None, scans[k], calib, k, n)
            panes = {
                "view3d": v3[0],
                "camera": cam_pane,
                "route": route_pane(640, 360, m0, gt_xyz, k),
                "strip": strip_pane(1280, 360, methods, k),
                "stats": stats_pane(640, 360, methods, k, n),
            }
        frame = compose(rects, panes)
        frame.save(tmp / f"{fi:06d}.jpg", quality=92)
        if ang is None:
            for name, kk in keys.items():
                if kk == k:
                    frame.save(out / "frames" / f"{'compare_' if compare else ''}{name}.png")
        if fi % 50 == 0:
            print(f"frame {fi}/{len(plan)} scan {k} {time.time() - t0:.0f}s", flush=True)
    encode(tmp, out / ("compare.mp4" if compare else "full.mp4"))
    hdir = tmp / "hl"
    hdir.mkdir()
    for j, fi in enumerate(highlight_frames(plan, worst_k, closure_k, a.every)):
        shutil.copy(tmp / f"{fi:06d}.jpg", hdir / f"{j:06d}.jpg")
    encode(hdir, out / ("compare_highlight.mp4" if compare else "highlight.mp4"), "31")
    shutil.rmtree(tmp)
    res = {
        "render_s": round(time.time() - t0, 1),
        "frames": len(plan),
        "every": a.every,
        "scans": n,
        "worst_scan": worst_k,
        "methods": {m.name: {**m.metrics, "final_running_ate": float(m.run_ate[-1]), "closure_scan_idx": m.closure_scans,
                             "verdict": m.verdict()[0], "bar_rpe_pct": BAR_PCT} for m in methods},
    }  # fmt: skip
    (out / ("compare_metrics.json" if compare else "metrics.json")).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "methods"}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scans", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR of a slam_benchmark.py output")
    ap.add_argument("--images", type=Path)
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.6, help="display-only map voxel (m)")
    ap.add_argument("--orbit-frames", type=int, default=90)
    render(ap.parse_args(argv))


if __name__ == "__main__":
    main()
