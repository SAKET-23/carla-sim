"""Drawing primitives for the evidence compositor: Pane (records every string it draws), ego-frame BEV, line plots."""

from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, FG, DIM = (20, 22, 28), (235, 235, 235), (150, 150, 160)
GREEN, RED, BLUE, AMBER = (56, 161, 105), (220, 50, 50), (43, 108, 176), (214, 158, 46)
PALETTE = {
    "Car": (0x2B, 0x6C, 0xB0),
    "Truck": (0x7B, 0x4F, 0xA3),
    "Cyclist": (0xC0, 0x56, 0x21),
    "Pedestrian": (0xC5, 0x30, 0x30),
}
APPROACHING, RECEDING, STATIC = (220, 50, 50), (43, 108, 176), (150, 150, 150)
HDR = 30


@cache
def font(size: int):
    return ImageFont.load_default(size=size)


def corners(x, y, z, length, width, height, yaw) -> np.ndarray:
    """(8,3) box corners; bottom 0-3, top 4-7."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = np.array([1, 1, -1, -1]) * length / 2, np.array([1, -1, -1, 1]) * width / 2
    xs, ys = x + c * dx - s * dy, y + s * dx + c * dy
    return np.array([[xs[i % 4], ys[i % 4], z + (-height / 2 if i < 4 else height / 2)] for i in range(8)])


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def to_ego(xy: np.ndarray, ego) -> np.ndarray:
    """World (N,2) -> ego frame for ego = (x, y, psi)."""
    c, s = np.cos(ego[2]), np.sin(ego[2])
    d = np.asarray(xy, float).reshape(-1, 2) - [ego[0], ego[1]]
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


class Pane:
    """A titled pane. Everything drawn through `text` is logged in `texts` (the numbers a viewer reads)."""

    def __init__(self, name: str, w: int, h: int):
        self.name, self.w, self.h = name, w, h
        self.img = Image.new("RGB", (w, h), BG)
        self.d = ImageDraw.Draw(self.img)
        self.texts: list[tuple[str, str]] = []

    def text(self, xy, s: str, fill=FG, size: int = 16, anchor: str = "la") -> None:
        self.d.text(xy, s, fill=fill, font=font(size), anchor=anchor)
        self.texts.append((self.name, s))

    def header(self, pack, tick: int) -> "Pane":
        fr = pack.frame(tick)
        self.d.rectangle([0, 0, self.w, HDR], fill=(40, 44, 56))
        self.text((8, 5), self.name, size=18)
        self.text(
            (self.w - 8, 5),
            f"tick {tick}  t={fr['sim_time']:.2f}s  frame {fr['frame_id']}",
            fill=DIM,
            size=16,
            anchor="ra",
        )
        self.d.rectangle([0, 0, self.w - 1, self.h - 1], outline=(70, 74, 86))
        return self

    def not_recorded(self, what: str) -> "Pane":
        msg = f"NOT RECORDED: {what}"
        self.text(
            (self.w // 2, self.h // 2),
            msg,
            fill=AMBER,
            size=min(22, max(10, int(1.7 * self.w / len(msg)))),
            anchor="mm",
        )
        return self

    def not_available(self, msg: str) -> "Pane":
        self.text(
            (self.w // 2, self.h // 2),
            msg,
            fill=AMBER,
            size=min(20, max(10, int(1.7 * self.w / len(msg)))),
            anchor="mm",
        )
        return self

    def fit(self, img: Image.Image, rect=None) -> tuple[float, int, int]:
        """Letterbox `img` into rect (default: below the header); returns (scale, x0, y0)."""
        x0, y0, w, h = rect or (0, HDR, self.w, self.h - HDR)
        s = min(w / img.width, h / img.height)
        im = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
        ox, oy = x0 + (w - im.width) // 2, y0 + (h - im.height) // 2
        self.img.paste(im, (ox, oy))
        return s, ox, oy

    def dashed(self, p0, p1, fill, width=2, dash=7) -> None:
        n = max(int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) // dash), 1)
        for i in range(0, n, 2):
            a, b = i / n, min((i + 1) / n, 1.0)
            self.d.line([p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a,
                         p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b], fill=fill, width=width)  # fmt: skip

    def bar(self, rect, frac: float, fill, label: str, centered: bool = False) -> None:
        x, y, w, h = rect
        self.d.rectangle([x, y, x + w, y + h], outline=DIM)
        if centered:
            a, b = sorted((x + w / 2, x + w / 2 + float(np.clip(frac, -1, 1)) * w / 2))
        else:
            a, b = x, x + w * float(np.clip(frac, 0, 1))
        self.d.rectangle([a, y, b, y + h], fill=fill)
        self.text((x + w + 8, y - 1), label, size=15)


class Bev:
    """Ego-frame top-down view in a pane rect: ego at the centre, +x up, +y left, `range_m` to the rect edge."""

    def __init__(self, pane: Pane, rect, range_m: float):
        self.p, (self.x0, self.y0, self.w, self.h), self.range = pane, rect, range_m
        self.s = min(self.w, self.h) / (2 * range_m)
        self.cx, self.cy = self.x0 + self.w / 2, self.y0 + self.h / 2

    def px(self, x, y) -> tuple[float, float]:
        return self.cx - y * self.s, self.cy - x * self.s

    def grid(self, step: float = 10.0) -> None:
        r = step
        while r <= self.range:
            e = r * self.s
            self.p.d.ellipse([self.cx - e, self.cy - e, self.cx + e, self.cy + e], outline=(48, 52, 62))
            self.p.text((self.cx + 3, self.cy - e), f"{r:.0f} m", fill=(100, 104, 116), size=12)
            r += step
        self.p.d.polygon([self.px(2.2, 0), self.px(-2.2, 1.0), self.px(-2.2, -1.0)], fill=(230, 230, 230))

    def points(self, pts: np.ndarray, zlo=-2.0, zhi=3.0) -> None:
        """LiDAR points coloured by height (blue low -> green -> yellow high)."""
        pts = pts[(np.abs(pts[:, 0]) <= self.range) & (np.abs(pts[:, 1]) <= self.range)]
        if not len(pts):
            return
        bins = np.clip(((pts[:, 2] - zlo) / (zhi - zlo) * 6).astype(int), 0, 5)
        cols = [(60, 90, 200), (50, 150, 200), (50, 190, 150), (90, 200, 90), (190, 210, 60), (250, 220, 60)]
        for b in range(6):
            sel = pts[bins == b]
            if len(sel):
                xy = np.column_stack([self.cx - sel[:, 1] * self.s, self.cy - sel[:, 0] * self.s])
                self.p.d.point([tuple(v) for v in xy], fill=cols[b])

    def poly(self, xy: np.ndarray, fill, width=2) -> None:
        if len(xy) > 1:
            self.p.d.line([self.px(x, y) for x, y in xy], fill=fill, width=width)

    def box(self, x, y, length, width, yaw, fill, dashed=False, w=2, label: str | None = None) -> None:
        c = corners(x, y, 0, length, width, 1, yaw)[:4]
        pts = [self.px(a, b) for a, b, _ in c]
        for i in range(4):
            (
                self.p.dashed
                if dashed
                else lambda a, b, f, width: self.p.d.line([*a, *b], fill=f, width=width)
            )(pts[i], pts[(i + 1) % 4], fill, w)
        if label:
            self.p.text((pts[0][0] + 3, pts[0][1] - 14), label, fill=fill, size=13)


def line_plot(pane: Pane, rect, t, series, cursor_t: float, bar=None, bar_label: str = "") -> None:
    """series: [(values, label, color)]; the cursor marks cursor_t; the legend prints each series' value at the cursor."""
    x0, y0, w, h = rect
    pane.d.rectangle([x0, y0, x0 + w, y0 + h], outline=(70, 74, 86))
    allv = np.concatenate([np.asarray(v, float) for v, _, _ in series] + ([[bar]] if bar is not None else []))
    allv = allv[np.isfinite(allv)]
    if not len(allv) or len(t) < 2:
        pane.text((x0 + w // 2, y0 + h // 2), "no data", fill=DIM, anchor="mm")
        return
    lo, hi = float(allv.min()), float(allv.max())
    hi = hi + 1e-6 if hi - lo < 1e-9 else hi
    m = 0.08 * (hi - lo)
    lo, hi = lo - m, hi + m
    tx = lambda tt: x0 + (tt - t[0]) / max(t[-1] - t[0], 1e-9) * w
    ty = lambda v: y0 + h - (v - lo) / (hi - lo) * h
    if bar is not None:
        pane.d.line([x0, ty(bar), x0 + w, ty(bar)], fill=AMBER, width=1)
        pane.text((x0 + w - 4, ty(bar) - 14), bar_label, fill=AMBER, size=12, anchor="ra")
    k = int(np.argmin(np.abs(np.asarray(t) - cursor_t)))
    for i, (v, label, color) in enumerate(series):
        v = np.asarray(v, float)
        pts = [(tx(a), ty(b)) for a, b in zip(t, v, strict=True) if np.isfinite(b)]
        if len(pts) > 1:
            pane.d.line(pts, fill=color, width=2)
        pane.text((x0 + 6, y0 + 4 + 16 * i), f"{label} {v[k]:.2f}", fill=color, size=14)
    pane.d.line([tx(cursor_t), y0, tx(cursor_t), y0 + h], fill=(255, 255, 255), width=1)
    pane.text((x0 + 4, y0 + h - 16), f"{lo:.1f}", fill=DIM, size=11)
    pane.text((x0 + 4, y0 + 2 + 16 * len(series)), f"max {hi:.1f}", fill=DIM, size=11)
