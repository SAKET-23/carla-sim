"""Turn a recorded CARLA run (run_scenario.py --record DIR) into an MP4 with a HUD. Runs on the Mac (needs ffmpeg).

DIR holds trace.npz, metrics.json, frames.csv and <view>/%06d.jpg. HUD values come from the trace row whose
index equals the frame's tick.
"""

import argparse
import csv
import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from hybrid_av.eval.metrics import ood_failed
from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.viz.hud import draw_hud as draw_supervisor_hud

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
_NAMES = ["", "collision", "collision", "collision", "red light", "stop sign", "off road"]


def _font(size: int):
    return ImageFont.load_default(size=size)


def load_frames(run: Path, view: str, n_rows: int) -> list[tuple[Path, int, float]]:
    """(file, tick, sim_time) of the view's frames that have a trace row, ordered by tick."""
    with (run / "frames.csv").open() as f:
        rows = [
            (run / r["file"], int(r["tick"]), float(r["sim_time"]))
            for r in csv.DictReader(f)
            if r["view"] == view
        ]
    return sorted((r for r in rows if r[1] < n_rows), key=lambda r: r[1])


LANE_HALF_WIDTH = 1.75  # m; approximation (3.5 m lane) around the route, real lane edges are not recorded
_RIBBON, _CENTRE, _DRIVEN = (50, 150, 255), (255, 220, 40), (255, 80, 200)


def load_cam(run: Path, view: str) -> dict:
    """Pinhole camera of `view` from rig.yaml: mount (x, z, pitch down in the library frame) and focal length in px."""
    s = next(s for s in yaml.safe_load((run / "rig.yaml").read_text())["sensors"] if s["id"] == view)
    a, m = s["attributes"], s["mount"]
    w, h = int(a["image_size_x"]), int(a["image_size_y"])
    return {
        "x": m["x"],
        "z": m["z"],
        "pitch": m["pitch"],
        "w": w,
        "h": h,
        "f": w / 2 / np.tan(np.radians(float(a["fov"])) / 2),
    }


def project_ground(pts, ego, cam, near: float = 1.0) -> np.ndarray:
    """(n, 2) world points on the ground plane (z = ego origin height) -> (n, 2) pixels, NaN where the point is
    closer than `near` m along the optical axis. Library frame: x forward, y left, psi counter-clockwise; the
    camera is pitched down by cam['pitch'] (CARLA negates y and pitch, the rig stores the library values)."""
    x, y, psi = ego
    d = np.asarray(pts, float).reshape(-1, 2) - (x, y)
    c, s = np.cos(psi), np.sin(psi)
    fwd, left, up = (
        c * d[:, 0] + s * d[:, 1] - cam["x"],
        -s * d[:, 0] + c * d[:, 1],
        np.full(len(d), -cam["z"]),
    )
    sp, cp = np.sin(cam["pitch"]), np.cos(cam["pitch"])
    depth = fwd * cp - up * sp
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam["w"] / 2 - cam["f"] * left / depth
        v = cam["h"] / 2 - cam["f"] * (fwd * sp + up * cp) / depth
    uv = np.column_stack([u, v])
    uv[depth < near] = np.nan
    return uv


def draw_path_overlay(
    img, tr, i: int, cam, ahead_m: float = 60.0, behind_m: float = 40.0, alpha: float = 0.4
):
    """Alpha-composite the lane ribbon (route +- LANE_HALF_WIDTH), the route centreline ahead of the ego and the driven path."""
    ego = (float(tr["x"][i]), float(tr["y"][i]), float(tr["psi"][i]))
    route = np.asarray(tr["route_xy"], float)
    j = int(np.argmin(np.hypot(*(route - ego[:2]).T)))
    seg = np.hypot(*np.diff(route, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    ahead = route[j : np.searchsorted(cum, cum[j] + ahead_m) + 1]
    if len(ahead) > 1:
        t = np.gradient(ahead, axis=0)
        n = np.column_stack([-t[:, 1], t[:, 0]]) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        left, right = (project_ground(ahead + k * LANE_HALF_WIDTH * n, ego, cam) for k in (1, -1))
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d, a = ImageDraw.Draw(ov), int(255 * alpha)
    if len(ahead) > 1:
        for k in range(len(ahead) - 1):
            quad = np.vstack([left[k], left[k + 1], right[k + 1], right[k]])
            if np.isfinite(quad).all():
                d.polygon([tuple(p) for p in quad], fill=(*_RIBBON, a))
        line = project_ground(ahead, ego, cam)
        for k in range(len(line) - 1):
            if np.isfinite(line[k : k + 2]).all():
                d.line(
                    [tuple(p) for p in line[k : k + 2]],
                    fill=(*_CENTRE, min(255, a + 60)),
                    width=max(3, img.width // 300),
                )
    past = np.column_stack([tr["x"][: i + 1], tr["y"][: i + 1]])[::-1]
    past = past[np.cumsum(np.r_[0, np.hypot(*np.diff(past, axis=0).T)]) <= behind_m]
    line = project_ground(past, ego, cam)
    for k in range(len(line) - 1):
        if np.isfinite(line[k : k + 2]).all():
            d.line(
                [tuple(p) for p in line[k : k + 2]],
                fill=(*_DRIVEN, min(255, a + 60)),
                width=max(3, img.width // 300),
            )
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def _bar(d, x, y, w, h, frac, color, label, font):
    d.rectangle([x, y, x + w, y + h], outline=(255, 255, 255, 160))
    d.rectangle([x, y, x + w * max(0.0, min(1.0, frac)), y + h], fill=color)
    d.text((x + w + 8, y - 2), label, fill="white", font=font)


def draw_hud(
    img: Image.Image, tr: dict, i: int, title: str, final: str, pip: Image.Image | None = None
) -> Image.Image:
    """Overlay the HUD for trace row `i` on a copy of `img`."""
    img = img.convert("RGBA")
    w, h = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    big, small = _font(int(h * 0.055)), _font(int(h * 0.027))
    d.rectangle([0, 0, w, int(h * 0.075)], fill=(0, 0, 0, 150))
    d.text((16, int(h * 0.01)), title, fill="white", font=small)
    d.text((w - 16, int(h * 0.01)), final, fill="white", font=small, anchor="ra")
    py, px = h - int(h * 0.20), 16
    d.rectangle([0, py - 10, int(w * 0.40), h], fill=(0, 0, 0, 150))
    d.text((px, py), f"{tr['vx'][i] * 3.6:5.1f} km/h", fill="white", font=big)
    bw, bh, y = int(w * 0.16), int(h * 0.016), py + int(h * 0.075)
    steer = float(tr["steer"][i])
    d.rectangle([px, y, px + bw, y + bh], outline=(255, 255, 255, 160))
    sx = sorted((px + bw / 2, px + bw / 2 + steer * bw / 2))  # left steer draws leftwards from the centre
    d.rectangle([sx[0], y, sx[1], y + bh], fill=(90, 170, 255))
    d.text((px + bw + 8, y - 2), f"steer {steer:+.2f}", fill="white", font=small)
    _bar(
        d,
        px,
        y + bh + 8,
        bw,
        bh,
        float(tr["throttle"][i]),
        (80, 200, 120),
        f"throttle {tr['throttle'][i]:.2f}",
        small,
    )
    _bar(
        d,
        px,
        y + 2 * bh + 16,
        bw,
        bh,
        float(tr["brake"][i]),
        (230, 80, 80),
        f"brake {tr['brake'][i]:.2f}",
        small,
    )
    d.text((int(w * 0.30), py + int(h * 0.075)), f"MPC {tr['solve_ms'][i]:.0f} ms", fill="white", font=small)
    frac = float(tr["route_s"][i]) / max(float(tr["route_s"][-1]), 1e-9)
    _bar(d, px, y + 3 * bh + 24, int(w * 0.34), bh, frac, (255, 200, 60), f"{100 * frac:.0f}%", small)
    code = int(tr["infraction"][i])
    if code:
        d.rectangle([w // 2 - 160, int(h * 0.09), w // 2 + 160, int(h * 0.09) + 44], fill=(200, 30, 30, 220))
        d.text(
            (w // 2, int(h * 0.09) + 22),
            f"INFRACTION: {_NAMES[min(code, len(_NAMES) - 1)]}",
            fill="white",
            font=small,
            anchor="mm",
        )
    img = Image.alpha_composite(img, ov)
    if pip is not None:
        pw = int(w * 0.25)
        p = pip.convert("RGB").resize((pw, int(pw * pip.height / pip.width)))
        img.paste(p, (w - pw - 16, int(h * 0.09)))
    return img.convert("RGB")


EGO_COLOR, ACTOR_COLOR = (60, 200, 90), (255, 140, 0)
_EGO_BOX = (
    4.7,
    1.9,
    -0.65,
)  # m, fallback for traces without `ego_box` (length, width, centre offset from CG)
GREEN, RED = (80, 220, 100), (255, 80, 80)


def _box(cx, cy, yaw, length, width):
    """Corners (4, 2) of an oriented box in a frame where yaw is measured from +x."""
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
    return np.column_stack([cx + c * pts[:, 0] - s * pts[:, 1], cy + s * pts[:, 0] + c * pts[:, 1]])


def steer_text(v: float) -> str:
    """trace `steer` is normalised [-1, 1], positive = right."""
    return f"steer {v:+.2f} ({'R' if v > 0 else 'L' if v < 0 else '-'})"


def outcome_label(trace_path: Path) -> str | None:
    """Run outcome from the metrics.json next to the trace (None if absent)."""
    try:
        m = json.loads((trace_path.parent / "metrics.json").read_text())
    except OSError:
        return None
    inf = m.get("infractions", {})
    if any(v for k, v in inf.items() if k.startswith("collision")):
        return "COLLISION"
    if m.get("deadlock"):
        return "DEADLOCK"
    if inf.get("timeout"):
        return "TIMEOUT"
    if inf.get("blocked"):
        return "BLOCKED"
    if m.get("route_completion", 0) < 0.99:
        return "ROUTE INCOMPLETE"
    try:  # the failure criteria need the family (config.json) and the metrics.json fields
        family = json.loads((trace_path.parent / "config.json").read_text())["args"]["family"]
        why = ood_reason(SimpleNamespace(**m), family)
    except (OSError, KeyError, TypeError):
        return "ROUTE DONE"
    return f"OOD FAILED ({why})" if why else "ROUTE DONE"


def ood_reason(result, family: str) -> str | None:
    """Why `ood_failed` holds (None when it does not): the first failing criterion for the label."""
    if not ood_failed(result, family):
        return None
    inf = result.infractions
    if family == "wet_curve":
        for bad, why in ((inf["off_road_m"] > 0, "off-road"), (result.max_lat_accel_ratio > 1.0, "lateral accel > mu g"),
                         (result.slack_friction_steps > 10, "friction slack")):  # fmt: skip
            if bad:
                return why
    return next((k for k, v in inf.items() if v), "route incomplete")


def with_final_row(trace) -> dict:
    """Append the post-step contact pose (trace `final_*` keys) as one extra row; no-op for older traces."""
    tr = dict(trace)
    if "final_pose" not in tr:
        return tr
    t, x, y, psi = tr["final_pose"]
    for key, v in (("t", t), ("x", x), ("y", y), ("psi", psi)):
        tr[key] = np.append(tr[key], v)
    n = len(tr["x"]) - 1
    for key in ("vx", "steer", "brake", "cross_track", "infraction"):
        if key in tr:
            tr[key] = np.append(tr[key], tr[key][-1])
    for key in ("actors_xy", "actors_yaw", "actors_lw"):
        if key in tr and f"final_{key}" in tr:
            tr[key] = np.concatenate([tr[key][:n], tr[f"final_{key}"][None]])
    return tr


def litesim_ticks(n: int, every: int) -> list[int]:
    """Every `every`-th tick plus always the last one (collisions are the last row)."""
    return sorted({*range(0, n, every), n - 1})


def render_litesim_frame(
    trace, i: int, size: int = 720, span_m: float = 60.0, outcome: str | None = None
) -> Image.Image:
    """Ego-centred top-down view of trace row `i`: ego heading is up, `span_m` metres across."""
    k = size / span_m
    ex, ey, psi = float(trace["x"][i]), float(trace["y"][i]), float(trace["psi"][i])
    c, s = np.cos(psi), np.sin(psi)
    length, width, off = (float(v) for v in trace["ego_box"]) if "ego_box" in trace else _EGO_BOX

    def px(xy):  # world (n, 2) -> pixel (n, 2)
        d = np.asarray(xy, float).reshape(-1, 2) - (ex, ey)
        return np.column_stack(
            [size / 2 - (-s * d[:, 0] + c * d[:, 1]) * k, size / 2 - (c * d[:, 0] + s * d[:, 1]) * k]
        )

    def poly(d, xy, fill):
        d.polygon([tuple(p) for p in px(xy)], fill=fill)

    img = Image.new("RGB", (size, size), (24, 24, 28))
    d = ImageDraw.Draw(img)
    small = _font(int(size * 0.028))
    for r in (10, 20, 30):  # range rings
        d.ellipse(
            [size / 2 - r * k, size / 2 - r * k, size / 2 + r * k, size / 2 + r * k], outline=(50, 50, 58)
        )
        d.text((size / 2 + 4, size / 2 - r * k), f"{r} m", fill=(90, 90, 100), font=small)
    for edge in trace.get("lane_edges_xy", ()):
        d.line([tuple(p) for p in px(edge)], fill=(120, 120, 130), width=max(1, size // 360))
    if "route_xy" in trace:
        d.line([tuple(p) for p in px(trace["route_xy"])], fill=(80, 140, 255), width=max(2, size // 180))
    past = np.column_stack([trace["x"][: i + 1], trace["y"][: i + 1]])
    if len(past) > 1:
        d.line([tuple(p) for p in px(past)], fill=(200, 200, 200), width=max(1, size // 360))
    if "actors_xy" in trace:
        for a in range(trace["actors_xy"].shape[1]):
            (ax, ay), yaw, (ln, wd) = (
                trace["actors_xy"][i, a],
                trace["actors_yaw"][i, a],
                trace["actors_lw"][i, a],
            )
            if np.isfinite([ax, ay, yaw, ln, wd]).all():
                poly(d, _box(ax, ay, yaw, ln, wd), ACTOR_COLOR)
    poly(d, _box(ex + c * off, ey + s * off, psi, length, width), EGO_COLOR)
    nose = off + length * 0.3  # white marker toward the front
    poly(d, _box(ex + c * nose, ey + s * nose, psi, length * 0.4, 0.3 * width), (255, 255, 255))
    lines = [f"t {trace['t'][i]:6.2f} s", f"{trace['vx'][i] * 3.6:5.1f} km/h",
             steer_text(float(trace['steer'][i])), f"cross-track {trace['cross_track'][i]:+.2f} m"]  # fmt: skip
    if "brake" in trace:
        lines.append(f"brake {trace['brake'][i]:.2f}")
    hud = _font(int(size * 0.035))
    d.rectangle([0, 0, int(size * 0.34), int(size * 0.045) * (len(lines) + 0.5)], fill=(0, 0, 0))
    for n, text in enumerate(lines):
        d.text((10, 8 + n * size * 0.045), text, fill="white", font=hud)
    if "infraction" in trace and (seen := np.flatnonzero(trace["infraction"][: i + 1])).size:  # latched
        code = int(trace["infraction"][seen[0]])
        d.text((size - 10, 8), f"INFRACTION: {_NAMES[min(code, len(_NAMES) - 1)]}",
               fill=(255, 80, 80), font=hud, anchor="ra")  # fmt: skip
    if outcome:
        d.text(
            (size / 2, size * 0.88),
            outcome,
            fill=GREEN if outcome == "ROUTE DONE" else RED,
            font=_font(int(size * 0.09)),
            anchor="mm",
        )
    return img


def ffmpeg_cmd(pattern: str, fps: float, out: Path) -> list[str]:
    return [
        FFMPEG, "-y", "-loglevel", "error", "-framerate", f"{fps:.4f}", "-i", pattern,
        "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]  # fmt: skip


def gif_cmd(video: Path, gif: Path, width: int) -> list[str]:
    vf = f"fps=10,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    return [FFMPEG, "-y", "-loglevel", "error", "-t", "12", "-i", str(video), "-vf", vf, str(gif)]


def make_gif(video: Path, gif: Path, max_bytes: int = 6_000_000) -> None:
    for width in (480, 360, 280):
        subprocess.run(gif_cmd(video, gif, width), check=True)
        if gif.stat().st_size <= max_bytes:
            return
    raise SystemExit(f"{gif} still above {max_bytes} bytes at the smallest width")


def load_supervisor_log(path: Path) -> list[tuple[SupervisorOutput, str, bool]]:
    """JSON lines, one per 10 Hz supervisor step: SupervisorOutput fields plus `behavior` and `aeb`."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [(SupervisorOutput(**{k: r[k] for k in SupervisorOutput.__dataclass_fields__}), r["behavior"], r["aeb"])
            for r in rows]  # fmt: skip


def with_supervisor_strip(img: Image.Image, entry: tuple[SupervisorOutput, str, bool]) -> Image.Image:
    """Frame with a black HUD strip below it (the BEV's own text sits top-left, so the HUD gets its own strip)."""
    strip = draw_supervisor_hud(Image.new("RGB", (img.width, int(img.height * 0.4))), *entry)
    out = Image.new("RGB", (img.width, img.height + strip.height))
    out.paste(img, (0, 0))
    out.paste(strip, (0, img.height))
    return out


def litesim_main(a) -> None:
    tr = with_final_row(np.load(a.litesim))
    ticks = litesim_ticks(len(tr["t"]), a.every)
    fps = a.speed / (float(np.median(np.diff(tr["t"]))) * a.every)
    outcome = outcome_label(a.litesim)
    sup = load_supervisor_log(a.supervisor_log) if a.supervisor_log else None
    sup_every = round(0.1 / float(np.median(np.diff(tr["t"]))))  # trace ticks per supervisor step
    hold = int(np.ceil(1.5 * fps))  # last frame held ~1.5 s
    with tempfile.TemporaryDirectory() as tmp:
        for n, i in enumerate(ticks):
            last = i == ticks[-1]
            img = render_litesim_frame(tr, i, outcome=outcome if last else None)
            if sup:
                img = with_supervisor_strip(img, sup[min(i // sup_every, len(sup) - 1)])
            if last and a.last_png:
                a.last_png.parent.mkdir(parents=True, exist_ok=True)
                img.save(a.last_png)
            for k in range(hold if last else 1):
                img.save(f"{tmp}/{n + k:06d}.jpg", quality=92)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(ffmpeg_cmd(f"{tmp}/%06d.jpg", fps, a.out), check=True)
    if a.preview_gif:
        make_gif(a.out, a.preview_gif)
    print(f"{len(ticks)} frames -> {a.out}")


def bev_arrow(obj) -> tuple[tuple[float, float], tuple[float, float]]:
    """World-frame arrow of a track: from its centre to where it is one second later."""
    return (obj.x, obj.y), (obj.x + obj.vx, obj.y + obj.vy)


def render_bev_frame(
    costmap, voxels_xy, tracks, preds, ego_xy, size_px=(640, 640), span_m=60.0
) -> np.ndarray:
    """RGB uint8 top-down view (odom x right, y up) centred on the ego: costmap, occupied voxels, track boxes with
    id and a velocity arrow, predicted hypotheses as ellipses every 1 s (line width grows with probability)."""
    w, h = size_px
    k = w / span_m  # px per m
    ex, ey = float(ego_xy[0]), float(ego_xy[1])
    xs, ys = ex + (np.arange(w) + 0.5 - w / 2) / k, ey - (np.arange(h) + 0.5 - h / 2) / k
    ci = np.floor((xs - costmap.origin[0]) / costmap.res).astype(int)
    ri = np.floor((ys - costmap.origin[1]) / costmap.res).astype(int)
    ok = ((ri >= 0) & (ri < costmap.cost.shape[0]))[:, None] & ((ci >= 0) & (ci < costmap.cost.shape[1]))[
        None, :
    ]
    cost = np.where(
        ok, costmap.cost[ri.clip(0, costmap.cost.shape[0] - 1)][:, ci.clip(0, costmap.cost.shape[1] - 1)], 0
    )
    f = (cost / 254.0)[..., None]
    img = Image.fromarray((np.array([24, 24, 28]) * (1 - f) + np.array([220, 50, 50]) * f).astype(np.uint8))
    d = ImageDraw.Draw(img)
    px = lambda x, y: ((x - ex) * k + w / 2, h / 2 - (y - ey) * k)
    for vx, vy in np.asarray(voxels_xy, float).reshape(-1, 2):
        cx, cy = px(vx, vy)
        d.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=(240, 240, 240))
    for po in preds:
        for hy in po.hypotheses:
            for j in range(10, len(hy.x), 10):
                a = hy.radius[j]
                b = hy.radius_across[j] if hy.radius_across is not None else a
                pts = [px(hy.x[j] + a * np.cos(u) * np.cos(hy.psi[j]) - b * np.sin(u) * np.sin(hy.psi[j]),
                          hy.y[j] + a * np.cos(u) * np.sin(hy.psi[j]) + b * np.sin(u) * np.cos(hy.psi[j]))
                       for u in np.linspace(0, 2 * np.pi, 25)]  # fmt: skip
                d.line(pts, fill=(80, 200, 255), width=max(1, round(1 + 4 * hy.prob)))
    font = _font(int(h * 0.028))
    for t in tracks:
        o = t.obj
        d.polygon([px(*p) for p in _box(o.x, o.y, o.yaw, o.length, o.width)], outline=ACTOR_COLOR, width=2)
        d.line([px(*p) for p in bev_arrow(o)], fill=(255, 230, 60), width=2)
        d.text(px(o.x, o.y), f"#{o.id}", fill="white", font=font)
    d.polygon([px(*p) for p in _box(ex, ey, 0.0, 4.7, 1.9)], fill=EGO_COLOR)
    return np.asarray(img)


def bev_frames(z):
    """RGB frames of a replay npz (our own file: tracks and preds are object arrays)."""
    off = np.concatenate([[0], np.cumsum(z["vox_n"])])
    for i in range(len(z["t"])):
        cm = SimpleNamespace(
            cost=z["cost"][i],
            res=float(z["res"]),
            origin=tuple(z["origin"][i] if z["origin"].ndim == 2 else z["origin"]),
        )
        yield render_bev_frame(
            cm, z["vox_xy"][off[i] : off[i + 1]], z["tracks"][i], z["preds"][i], z["ego_xy"][i]
        )


def bev_main(a) -> None:
    z = np.load(a.bev, allow_pickle=True)
    fps = a.speed / float(np.median(np.diff(z["t"])))
    chase = sorted(a.chase.glob("*.jpg")) if a.chase else []
    with tempfile.TemporaryDirectory() as tmp:
        for i, fr in enumerate(bev_frames(z)):
            im = Image.fromarray(fr)
            if chase:
                c = Image.open(chase[min(i, len(chase) - 1)]).convert("RGB").resize((im.width, im.height))
                im = Image.fromarray(np.hstack([np.asarray(c), fr]))
            im.save(f"{tmp}/{i:06d}.jpg", quality=92)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(ffmpeg_cmd(f"{tmp}/%06d.jpg", fps, a.out), check=True)
    print(f"{len(z['t'])} frames -> {a.out}")


_CTX = None  # run-mode render context, set in main() before the frame loop (read by forked workers)


def _render_run_frame(job) -> None:
    n, (path, tick, _) = job
    c = _CTX
    view = "chase" if c.side else c.view
    im = Image.open(path).convert("RGB")
    if c.overlay:
        im = draw_path_overlay(im, c.tr, tick, c.cams[view])
    pip = None
    if tick in c.bev:
        pip = Image.open(c.bev[tick]).convert("RGB")
        if c.overlay:
            pip = draw_path_overlay(pip, c.tr, tick, c.cams["bev"])
    out = draw_hud(im, c.tr, tick, c.title, c.final, None if c.side else pip)
    if c.side and pip:
        half = (out.width // 2, out.height // 2)
        out = Image.fromarray(np.hstack([np.asarray(out.resize(half)), np.asarray(pip.resize(half))]))
    out.save(f"{c.tmp}/{n:06d}.jpg", quality=92)


def _render_run_frames(jobs) -> None:
    for job in jobs:
        _render_run_frame(job)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--litesim", type=Path, metavar="TRACE", help="LiteSim BEV mode: render a trace.npz")
    ap.add_argument(
        "--bev", type=Path, metavar="NPZ", help="costmap + tracks + predictions BEV from a replay npz"
    )
    ap.add_argument("--chase", type=Path, help="--bev: directory of chase-camera jpgs shown beside the BEV")
    ap.add_argument("--every", type=int, default=2, help="--litesim: render every n-th tick")
    ap.add_argument("--last-png", type=Path, help="--litesim: also save the last frame as a PNG")
    ap.add_argument("--supervisor-log", type=Path, help="--litesim: JSON-lines supervisor log, draws the HUD")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--view", default="chase", help="chase, bev or side (chase + BEV side by side)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
    ap.add_argument("--preview-gif", type=Path)
    ap.add_argument(
        "--overlay", choices=["path"], help="draw the route lane ribbon, centreline and driven path"
    )
    ap.add_argument("--title", help="title strip text (default: scenario, seed and run directory)")
    ap.add_argument(
        "--workers", type=int, default=min(8, os.cpu_count() or 1), help="frame-drawing processes (run mode)"
    )
    a = ap.parse_args(argv)
    if a.bev:
        return bev_main(a)
    if a.litesim:
        return litesim_main(a)
    if not a.run:
        ap.error("one of --run, --litesim or --bev is required")
    tr = dict(np.load(a.run / "trace.npz"))
    meta = json.loads((a.run / "metrics.json").read_text())
    frames = load_frames(a.run, "chase" if a.view == "side" else a.view, len(tr["t"]))
    if len(frames) < 2:
        raise SystemExit(f"fewer than 2 {a.view} frames with a trace row in {a.run}")
    side = a.view == "side"  # chase and BEV next to each other
    bev = {t: f for f, t, _ in load_frames(a.run, "bev", len(tr["t"]))} if a.view != "bev" else {}
    cams = {v: load_cam(a.run, v) for v in ("chase", "bev")} if a.overlay else {}
    title = a.title or f"{meta['scenario']} seed {meta['seed']} - {a.run.name}"
    final = f"completion {100 * meta['route_completion']:.0f}%   score {meta['driving_score']:.0f}"
    dt = float(np.median(np.diff([f[2] for f in frames])))
    global _CTX
    with tempfile.TemporaryDirectory() as tmp:
        _CTX = SimpleNamespace(tr=tr, side=side, view=a.view, overlay=a.overlay, bev=bev, cams=cams, title=title,
                               final=final, tmp=tmp)  # fmt: skip
        jobs = list(enumerate(frames))
        if a.workers > 1:  # fork: children inherit _CTX and the function, nothing is pickled
            ctx = multiprocessing.get_context("fork")
            procs = [
                ctx.Process(target=_render_run_frames, args=(jobs[w :: a.workers],)) for w in range(a.workers)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            if any(p.exitcode for p in procs):
                raise SystemExit("a frame-drawing process failed")
        else:
            _render_run_frames(jobs)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(ffmpeg_cmd(f"{tmp}/%06d.jpg", a.speed / dt, a.out), check=True)
    if a.preview_gif:
        make_gif(a.out, a.preview_gif)
    print(f"{len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
