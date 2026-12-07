"""LaneGraph from the CARLA waypoint API (map.get_topology, Waypoint.next / get_left_lane / lane_change). Never imports carla.

One segment per lane section (a topology pair). Coordinates are converted to the library frame (y flipped)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from hybrid_av.planning.lane_graph import LaneGraph, _length
from hybrid_av.sim.carla_backend.convert import loc_to_lib
from hybrid_av.types import LaneSegment

_SPEED = 13.89  # shortcut: CARLA waypoints carry no speed limit, one 50 km/h limit for every lane; read the speed-limit signs if routing needs it


def _key(w) -> tuple[int, int, int]:
    return (w.road_id, w.section_id, w.lane_id)


def _walk(entry, exit_, spacing: float) -> list:
    pts, cur = [entry], entry
    while True:
        nxt = [w for w in cur.next(spacing) if _key(w) == _key(entry)]
        if not nxt:
            break
        pts.append(cur := nxt[0])
        if len(pts) > 100_000:  # a section that never ends
            break
    pts.append(exit_)
    return pts


def lane_graph_from_carla(carla_map, spacing: float = 2.0) -> LaneGraph:
    segs: dict[int, LaneSegment] = {}
    wps: dict[int, list] = {}
    by_key: dict[tuple, int] = {}
    for entry, exit_ in carla_map.get_topology():
        if str(entry.lane_type) != "Driving" or _key(entry) in by_key:
            continue
        pts = _walk(entry, exit_, spacing)
        xy = [loc_to_lib(p.transform.location.x, p.transform.location.y, 0.0)[:2] for p in pts]
        keep = [0] + [i for i in range(1, len(xy)) if np.hypot(*np.subtract(xy[i], xy[i - 1])) > 1e-6]
        sid = len(segs)
        by_key[_key(entry)] = sid
        wps[sid] = [pts[i] for i in keep]
        c = np.array([xy[i] for i in keep], dtype=float)
        segs[sid] = LaneSegment(
            sid, entry.road_id, entry.lane_id, c, np.array([p.lane_width for p in wps[sid]], dtype=float),
            _SPEED, "driving", False, False,
        )  # fmt: skip
    g = nx.DiGraph()
    g.add_nodes_from(segs)

    def add(u, v, kind):
        ln = 0.0 if kind.startswith("lane_change") else _length(segs[u].center)
        g.add_edge(u, v, kind=kind, length=ln, cost=ln / segs[u].speed_limit)

    for u, ws in wps.items():
        for w in ws[-1].next(spacing):
            v = by_key.get(_key(w))
            if v is not None and v != u:
                add(u, v, "junction" if w.is_junction and not ws[-1].is_junction else "successor")
        for side, getter in (("left", "get_left_lane"), ("right", "get_right_lane")):
            for w in ws:
                if str(w.lane_change) not in ("Both", side.capitalize()):
                    continue
                nb = getattr(w, getter)()
                v = by_key.get(_key(nb)) if nb is not None and str(nb.lane_type) == "Driving" else None
                if v is not None and v != u and nb.lane_id * w.lane_id > 0:  # same driving direction
                    add(u, v, f"lane_change_{side}")
                    break
    for u, v, d in g.edges(data=True):
        if d["kind"] == "lane_change_left":
            segs[u] = _flag(segs[u], change_left=True)
        elif d["kind"] == "lane_change_right":
            segs[u] = _flag(segs[u], change_right=True)
    return LaneGraph(segs, g)


def _flag(s: LaneSegment, **kw) -> LaneSegment:
    import dataclasses

    return dataclasses.replace(s, **kw)
