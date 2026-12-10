"""Dubins shortest paths (forward-only, radius r): length and sampling. Six words as in the standard closed form."""

import numpy as np

_2PI = 2 * np.pi


def _m(a):
    return a % _2PI


def dubins(q0, q1, r):
    """Best (length, word, (t, p, q) in units of r) from pose q0 to q1, or None."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    d = np.hypot(dx, dy) / r
    th = _m(np.arctan2(dy, dx))
    a, b = _m(q0[2] - th), _m(q1[2] - th)
    sa, ca, sb, cb, cab = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.cos(a - b)
    out = []
    t2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if t2 >= 0:
        g = np.arctan2(cb - ca, d + sa - sb)
        out.append(("LSL", _m(-a + g), np.sqrt(t2), _m(b - g)))
    t2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if t2 >= 0:
        g = np.arctan2(ca - cb, d - sa + sb)
        out.append(("RSR", _m(a - g), np.sqrt(t2), _m(-b + g)))
    t2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if t2 >= 0:
        p = np.sqrt(t2)
        g = np.arctan2(-ca - cb, d + sa + sb) - np.arctan2(-2.0, p)
        out.append(("LSR", _m(-a + g), p, _m(-b + g)))
    t2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if t2 >= 0:
        p = np.sqrt(t2)
        g = np.arctan2(ca + cb, d - sa - sb) - np.arctan2(2.0, p)
        out.append(("RSL", _m(a - g), p, _m(b - g)))
    c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(c) <= 1:
        p = _m(_2PI - np.arccos(c))
        t = _m(a - np.arctan2(ca - cb, d - sa + sb) + p / 2)
        out.append(("RLR", t, p, _m(a - b - t + p)))
    c = (6 - d * d + 2 * cab - 2 * d * (sa - sb)) / 8
    if abs(c) <= 1:
        p = _m(_2PI - np.arccos(c))
        t = _m(-a - np.arctan2(ca - cb, d + sa - sb) + p / 2)
        out.append(("LRL", t, p, _m(b - a - t + p)))
    if not out:
        return None
    w, t, p, q = min(out, key=lambda o: o[1] + o[2] + o[3])
    return (t + p + q) * r, w, (t, p, q)


def dubins_length(q0, q1, r):
    res = dubins(q0, q1, r)
    return np.inf if res is None else res[0]


def dubins_sample(q0, q1, r, ds=0.25, max_len=np.inf):
    """Poses (N, 3) along the Dubins path, at most `max_len` long (ends at q1 when shorter), or None."""
    res = dubins(q0, q1, r)
    if res is None:
        return None
    total, word, segs = res
    n = max(2, int(np.ceil(min(total, max_len) / ds)) + 1)
    s = np.linspace(0, min(total, max_len), n)
    x, y, h = q0
    pts = np.empty((n, 3))
    start = 0.0
    done = np.zeros(n, bool)
    for ch, ln in zip(word, segs):
        ln *= r
        k = {"L": 1.0, "R": -1.0, "S": 0.0}[ch] / r if ch != "S" else 0.0
        m = (s >= start) & (s <= start + ln + 1e-12) & ~done
        u = s[m] - start
        if k == 0:
            pts[m] = np.c_[x + u * np.cos(h), y + u * np.sin(h), np.full(u.shape, h)]
        else:
            pts[m] = np.c_[
                x + (np.sin(h + k * u) - np.sin(h)) / k, y - (np.cos(h + k * u) - np.cos(h)) / k, h + k * u
            ]
        done |= m
        if k == 0:
            x, y = x + ln * np.cos(h), y + ln * np.sin(h)
        else:
            x, y, h = (
                x + (np.sin(h + k * ln) - np.sin(h)) / k,
                y - (np.cos(h + k * ln) - np.cos(h)) / k,
                h + k * ln,
            )
        start += ln
    return pts
