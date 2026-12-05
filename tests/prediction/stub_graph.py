"""Lane graph built from polylines, using X2's LaneGraph class (tests only)."""

import networkx as nx
import numpy as np

from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.types import LaneSegment


def stub_graph_from_polylines(polylines, width=3.5, lane_change=False, speed_limit=13.89):
    """Polyline i is segment i. A segment whose end meets the start of others (< 0.5 m) gets successor
    edges, or junction edges if it meets several. With lane_change, parallel polylines one lane apart
    get lane_change_left/right edges and the matching change_left/change_right marking flags."""
    cs = [np.asarray(p, float) for p in polylines]
    edges = []
    for i, a in enumerate(cs):
        nxt = [j for j, b in enumerate(cs) if j != i and np.hypot(*(a[-1] - b[0])) < 0.5]
        edges += [(i, j, "junction" if len(nxt) > 1 else "successor") for j in nxt]
    left, right = set(), set()
    if lane_change:
        for i, a in enumerate(cs):
            d = a[-1] - a[0]
            d /= np.hypot(*d)
            for j, b in enumerate(cs):
                off = b[len(b) // 2] - a[len(a) // 2]
                lat = d[0] * off[1] - d[1] * off[0]  # left of segment i is positive
                if j != i and abs(off @ d) < 1.0 and 0.5 * width < abs(lat) < 1.5 * width:
                    (left if lat > 0 else right).add(i)
                    edges.append((i, j, "lane_change_left" if lat > 0 else "lane_change_right"))
    segs = {
        i: LaneSegment(i, i, -1, c, np.full(len(c), width), speed_limit, "driving", i in left, i in right)
        for i, c in enumerate(cs)
    }
    g = nx.DiGraph()
    g.add_nodes_from(segs)
    for u, v, kind in edges:
        g.add_edge(u, v, kind=kind, length=0.0, cost=0.0)
    return LaneGraph(segs, g)


def line(x0, y0, x1, y1, step=1.0):
    n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step) + 1)
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def arc(cx, cy, r, a0, a1, step=1.0):
    th = np.linspace(a0, a1, max(2, int(abs(a1 - a0) * r / step) + 1))
    return np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)
