"""Comparison videos for scripts/compare_planners.py: 2x2 panes (one planner each, same scene), 1920x1080, 10 fps."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hybrid_av.planning.baselines.scene import P, scenes

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
W, H, HEAD, FOOT, GROW, HOLD = 960, 540, 78, 22, 100, 40
PANES = {  # the 4th pane is the lattice where the scene has a lane, else the improved potential field
    True: ["hybrid_astar", "informed_rrt_star", "apf_classic", "frenet_lattice"],
    False: ["hybrid_astar", "informed_rrt_star", "apf_classic", "apf_improved"],
}
EDGE = {"frenet_lattice": (120, 150, 210), "apf_classic": (150, 60, 170), "apf_improved": (150, 60, 170)}
F = lambda n: ImageFont.load_default(size=n)


def _box(q):
    c, s = np.cos(q[2]), np.sin(q[2])
    pts = [(a, b) for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
    return [
        (q[0] + a * P.length / 2 * c - b * P.width / 2 * s, q[1] + a * P.length / 2 * s + b * P.width / 2 * c)
        for a, b in pts
    ]


class Pane:
    def __init__(self, scene, name, plan, m):
        self.sc, self.name, self.plan, self.m = scene, name, plan, m
        xr, yr = scene.xlim[1] - scene.xlim[0], scene.ylim[1] - scene.ylim[0]
        self.k = min((W - 20) / xr, (H - HEAD - FOOT - 10) / yr)
        self.ox, self.oy = (W - xr * self.k) / 2, HEAD + (H - HEAD - FOOT - yr * self.k) / 2
        im = Image.new("RGB", (W, H), (248, 248, 246))
        d = ImageDraw.Draw(im)
        d.rectangle(
            [self.ox, self.oy, self.ox + xr * self.k, self.oy + yr * self.k],
            outline=(170, 170, 170),
            fill=(255, 255, 255),
        )
        for r in scene.rects:
            d.polygon([self.px(*p) for p in self._rect(r)], fill=(95, 95, 100))
        self._car(d, scene.start, (30, 150, 60))
        self._car(d, scene.goal, (210, 40, 40))
        self.bg = im
        self.layer = im.copy()
        self.k0 = 0

    def px(self, x, y):
        return (self.ox + (x - self.sc.xlim[0]) * self.k, self.oy + (self.sc.ylim[1] - y) * self.k)

    @staticmethod
    def _rect(r):
        cx, cy, ln, wd, psi = r
        c, s = np.cos(psi), np.sin(psi)
        return [
            (cx + a * ln / 2 * c - b * wd / 2 * s, cy + a * ln / 2 * s + b * wd / 2 * c)
            for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        ]

    def _car(self, d, q, col, w=2):
        pts = [self.px(*p) for p in _box(q)]
        d.polygon(pts, outline=col, width=w)
        d.line(
            [self.px(q[0], q[1]), self.px(q[0] + 2.3 * np.cos(q[2]), q[1] + 2.3 * np.sin(q[2]))],
            fill=col,
            width=w,
        )

    def frame(self, j):
        tr, n = self.plan.trace, len(self.plan.trace)
        f = min(1.0, j / GROW)
        k1 = round(f * n)
        d = ImageDraw.Draw(self.layer)
        if k1 < self.k0:
            self.layer, self.k0 = self.bg.copy(), 0
            d = ImageDraw.Draw(self.layer)
        col = EDGE.get(self.name, (70, 110, 200))
        for pts, _ in tr[self.k0 : k1]:
            d.line([self.px(*p) for p in pts], fill=col, width=1)
        self.k0 = k1
        im = self.layer.copy()
        d = ImageDraw.Draw(im)
        done = j >= GROW
        trail = self.plan.path if self.plan.path is not None else self.plan.info.get("trail")
        if done and trail is not None:
            ok = self.plan.path is not None
            d.line([self.px(*p[:2]) for p in trail], fill=(240, 130, 20) if ok else (200, 30, 30), width=4)
            if ok:
                for q in trail[:: max(1, len(trail) // 12)]:
                    self._car(d, q, (240, 130, 20), 1)
        if done and self.plan.path is None and self.plan.trace:
            e = self.px(*self.plan.trace[-1][0][-1])
            d.line([e[0] - 9, e[1] - 9, e[0] + 9, e[1] + 9], fill=(200, 30, 30), width=4)
            d.line([e[0] - 9, e[1] + 9, e[0] + 9, e[1] - 9], fill=(200, 30, 30), width=4)
        # header: title, live counters, verdict
        t = tr[k1 - 1][1] if k1 else 0.0
        m = self.m
        d.rectangle([0, 0, W, HEAD], fill=(30, 34, 44))
        d.text((12, 6), f"{self.sc.name}  |  {self.name}", fill="white", font=F(24))
        shown = done
        cnt = f"nodes {int(f * self.plan.nodes):>5}   time {t * 1e3:7.0f} ms   "
        cnt += (
            f"length {m['length']:.1f} m   clearance {m['clearance']:.2f} m   kappa {m['kappa']:.2f}"
            if shown and m["success"]
            else "length --   clearance --"
        )
        d.text((12, 38), cnt, fill=(210, 220, 235), font=F(20))
        if shown:
            verdict = (
                "SUCCESS"
                if m["success"]
                else (
                    "THEORETICAL FAILURE: local minimum"
                    if self.plan.stuck and self.name == "apf_classic" and self.sc.name == "u_trap"
                    else "FAILED " + ("(stuck)" if self.plan.stuck else "(no collision-free path to goal)")
                )
            )
            if m["success"] and not m["feasible"]:
                verdict += "  (curvature > bicycle limit)"
            d.text(
                (W - 12, 8),
                verdict,
                fill=(120, 230, 120) if m["success"] else (255, 110, 110),
                font=F(20),
                anchor="ra",
            )
        d.text(
            (W - 12, H - FOOT + 2), f"frame {j + 1}/{GROW + HOLD}", fill=(90, 90, 90), font=F(15), anchor="ra"
        )
        return im


def render_scene(sname, first, outdir: Path) -> Path:
    sc = scenes()[sname]
    names = PANES[sc.route_y is not None]
    panes = [Pane(sc, n, *first[(sname, n)]) for n in names]
    d = outdir / sname
    (d / "frames").mkdir(parents=True, exist_ok=True)
    mp4 = d / "video_2x2.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        for j in range(GROW + HOLD):
            im = Image.new("RGB", (2 * W, 2 * H))
            for i, p in enumerate(panes):
                im.paste(p.frame(j), ((i % 2) * W, (i // 2) * H))
            im.save(f"{tmp}/{j:04d}.png")
            if j in (0, GROW // 2, GROW + HOLD - 1):
                im.save(d / "frames" / f"{sname}_{j:03d}.png")
        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "10",
                "-i",
                f"{tmp}/%04d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "27",
                str(mp4),
            ],
            check=True,
        )
    (d / "metrics.json").write_text(
        json.dumps(
            {
                n: dict(
                    **first[(sname, n)][1], time_s=first[(sname, n)][0].time, nodes=first[(sname, n)][0].nodes
                )
                for n in names
                if (sname, n) in first
            },
            indent=1,
            default=float,
        )
    )
    return mp4


def render_all(first, outdir: Path):
    vids = [render_scene(s, first, outdir) for s in scenes()]
    lst = outdir / "concat.txt"
    lst.write_text("".join(f"file '{v.resolve()}'\n" for v in vids))
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c",
            "copy",
            str(outdir / "highlight.mp4"),
        ],
        check=True,
    )
    print("videos:", *vids, outdir / "highlight.mp4")
