"""Lane graph: LaneSegment nodes, successor / lane-change / junction edges (planning-1 task 2)."""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from hybrid_av.types import LaneSegment

_LANE_W = 3.5
_SPEEDS = (8.33, 11.11, 13.89)
_CONNECTOR_SPEED = 8.33


def _length(c: np.ndarray) -> float:
    return float(np.hypot(*np.diff(c, axis=0).T).sum())


class LaneGraph:
    def __init__(self, segments: dict[int, LaneSegment], graph: nx.DiGraph):
        self.segments = segments
        self.graph = graph
        self._pieces = None  # lazy (A, B, owner, heading, midpoint tree, half longest piece)

    # --- construction ---
    @staticmethod
    def synthetic(
        n_roads_x: int, n_roads_y: int, lanes: int, block_m: float = 200.0, seed: int = 0
    ) -> LaneGraph:
        """Grid of n_roads_x * n_roads_y intersections; each block link is two directed roads of `lanes` lanes.

        Road segments end `h` short of each intersection; one connector segment per (in-lane, out-road)
        crosses it. road->connector edges are `junction`, connector->road edges are `successor`.
        Lane-change edges cost 0 (as CARLA's planner); the lane-change penalty belongs to the router.
        Unlike CARLA/OpenDRIVE (positive lane ids for the opposite direction of one road), each direction
        here has its own road_id with negative lane ids, so do not expect the same numbering.
        """
        rng = np.random.default_rng(seed)
        h = lanes * _LANE_W + 4.0
        segs: dict[int, LaneSegment] = {}
        edges: list[tuple[int, int, str]] = []
        nodes = [(i, j) for i in range(n_roads_x) for j in range(n_roads_y)]
        links = [(a, b) for a in nodes for b in nodes if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
        pos = lambda n: np.array([n[0] * block_m, n[1] * block_m])
        road_lane: dict[tuple, int] = {}  # (a, b, k) -> seg id
        dirs: dict[tuple, np.ndarray] = {}

        def add(road_id, lane_id, center, speed, cl, cr):
            sid = len(segs)
            segs[sid] = LaneSegment(
                sid, road_id, lane_id, center, np.full(len(center), _LANE_W), speed, "driving", cl, cr
            )
            return sid

        def lane_pt(a, d, k, along):
            return pos(a) + d * along + np.array([d[1], -d[0]]) * (k + 0.5) * _LANE_W

        for road_id, (a, b) in enumerate(links):
            d = (pos(b) - pos(a)) / block_m
            dirs[(a, b)] = d
            speed = float(rng.choice(_SPEEDS))
            n = int(np.ceil((block_m - 2 * h) / 1.9)) + 1
            ts = np.linspace(h, block_m - h, n)
            for k in range(lanes):
                c = np.stack([lane_pt(a, d, k, t) for t in ts])
                road_lane[(a, b, k)] = add(road_id, -(k + 1), c, speed, k > 0, k < lanes - 1)
        for k_ in range(lanes):  # lane-change edges between neighbours of one directed road
            for a, b in links:
                if k_ > 0:
                    edges.append((road_lane[(a, b, k_)], road_lane[(a, b, k_ - 1)], "lane_change_left"))
                if k_ < lanes - 1:
                    edges.append((road_lane[(a, b, k_)], road_lane[(a, b, k_ + 1)], "lane_change_right"))
        cid = len(links)
        for node in nodes:
            for a, n_ in links:
                if n_ != node:
                    continue
                for n2, b in links:
                    if n2 != node or b == a:
                        continue  # no U-turn
                    d_in, d_out = dirs[(a, n_)], dirs[(n2, b)]
                    for k in range(lanes):
                        p0, p2 = lane_pt(a, d_in, k, block_m - h), lane_pt(n2, d_out, k, h)
                        m = np.array([d_in, -d_out]).T
                        ctrl = (
                            p0 + d_in * np.linalg.solve(m, p2 - p0)[0]
                            if abs(np.linalg.det(m)) > 1e-9
                            else (p0 + p2) / 2
                        )
                        t = np.linspace(0.0, 1.0, int(np.ceil(np.hypot(*(p2 - p0)) / 1.0)) + 2)[:, None]
                        c = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t**2 * p2
                        s = add(cid, -(k + 1), c, _CONNECTOR_SPEED, False, False)
                        edges.append((road_lane[(a, n_, k)], s, "junction"))
                        edges.append((s, road_lane[(n2, b, k)], "successor"))
                cid += 1
        g = nx.DiGraph()
        g.add_nodes_from(segs)
        for u, v, kind in edges:
            ln = 0.0 if kind.startswith("lane_change") else _length(segs[u].center)  # penalty is A4's
            g.add_edge(u, v, kind=kind, length=ln, cost=ln / segs[u].speed_limit)
        return LaneGraph(segs, g)

    def to_json(self, path: str) -> None:
        segs = [
            {
                "id": s.id,
                "road_id": s.road_id,
                "lane_id": s.lane_id,
                "center": s.center.tolist(),
                "width": s.width.tolist(),
                "speed_limit": s.speed_limit,
                "lane_type": s.lane_type,
                "change_left": s.change_left,
                "change_right": s.change_right,
            }
            for s in self.segments.values()
        ]
        edges = [[u, v, d["kind"], d["length"], d["cost"]] for u, v, d in self.graph.edges(data=True)]
        with open(path, "w") as f:
            json.dump({"segments": segs, "edges": edges}, f)

    @staticmethod
    def from_json(path: str) -> LaneGraph:
        with open(path) as f:
            data = json.load(f)
        segs = {}
        for d in data["segments"]:
            d["center"], d["width"] = np.array(d["center"]), np.array(d["width"])
            segs[d["id"]] = LaneSegment(**d)
        g = nx.DiGraph()
        g.add_nodes_from(segs)
        for u, v, kind, ln, cost in data["edges"]:
            g.add_edge(u, v, kind=kind, length=ln, cost=cost)
        return LaneGraph(segs, g)

    # --- queries ---
    def nearest_segment(self, x: float, y: float, psi: float | None = None) -> int:
        return int(self.nearest_segments(np.array([[x, y]]), None if psi is None else np.array([psi]))[0])

    def nearest_segments(self, xy: np.ndarray, psi: np.ndarray | None = None) -> np.ndarray:
        """nearest_segment for N points at once (xy (N, 2), psi (N,))."""
        closest, by_heading = self.nearest_pair(xy, psi)
        return closest if psi is None else by_heading

    def nearest_pair(
        self, xy: np.ndarray, psi: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """(nearest_segment(x, y), nearest_segment(x, y, psi)) for N points in one pass. A KD-tree on the piece midpoints picks, per point,
        a superset of the pieces within 2 m of the nearest; the exact distances are then taken over those alone."""
        if self._pieces is None:
            ids = list(self.segments)
            a = np.concatenate([self.segments[i].center[:-1] for i in ids])
            b = np.concatenate([self.segments[i].center[1:] for i in ids])
            owner = np.concatenate([np.full(len(self.segments[i].center) - 1, i) for i in ids])
            half = 0.5 * np.hypot(*(b - a).T).max()
            self._pieces = (a, b, owner, np.arctan2(*(b - a).T[::-1]), cKDTree(0.5 * (a + b)), half)
        a, b, owner, head, tree, half = self._pieces
        # dist <= d_mid_nearest + half, and the heading window reaches 2 m beyond it: d_mid <= dmin + 2 + half
        cand = tree.query_ball_point(xy, tree.query(xy)[0] + 2 * half + 2.0 + 1e-9)
        width = max(map(len, cand))
        idx = np.zeros((len(xy), width), int)  # padded with the first candidate, masked out below
        pad = np.zeros((len(xy), width), bool)
        for k, c in enumerate(cand):
            idx[k, : len(c)], idx[k, len(c) :], pad[k, : len(c)] = np.sort(c), min(c), True
        p = xy[:, None, :]
        ab = b[idx] - a[idx]
        t = np.clip(((p - a[idx]) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-12), 0.0, 1.0)
        dist = np.hypot(*(a[idx] + t[..., None] * ab - p).transpose(2, 0, 1))
        dist[~pad] = np.inf
        closest = owner[idx[np.arange(len(xy)), np.argmin(dist, 1)]]
        if psi is None:
            return closest, None
        dpsi = np.abs((head[idx] - psi[:, None] + np.pi) % (2 * np.pi) - np.pi)
        dpsi[dist > dist.min(1, keepdims=True) + 2.0] = np.inf
        return closest, owner[idx[np.arange(len(xy)), np.argmin(dpsi, 1)]]

    def in_junction(self, seg_id: int) -> bool:
        return any(d["kind"] == "junction" for _, _, d in self.graph.in_edges(seg_id, data=True))

    def edge_cost(self, u: int, v: int) -> float:
        return self.graph[u][v]["cost"]
