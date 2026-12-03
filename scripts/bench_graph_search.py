"""P1-E1: Dijkstra vs A* on synthetic lane graphs. Writes results/litesim/x2/p1_e1.json."""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import networkx as nx
import numpy as np

from hybrid_av.planning.lane_graph import LaneGraph

_V_MAX = 13.89  # largest speed limit of LaneGraph.synthetic: keeps the A* heuristic admissible


def _grid_for(nodes: int, lanes: int = 2) -> int:
    per = len(LaneGraph.synthetic(12, 12, lanes).segments) / 144  # segments per intersection (approx.)
    return max(2, round((nodes / per) ** 0.5))


def _bench_one(size: int, pairs: int, rng) -> dict:
    g = LaneGraph.synthetic(_grid_for(size), _grid_for(size), 2)
    start = {i: s.center[0] for i, s in g.segments.items()}

    def heur(u, v):
        return float(np.hypot(*(start[u] - start[v]))) / _V_MAX

    def cost(p):
        return sum(g.edge_cost(u, v) for u, v in pairwise(p))

    ids = list(g.segments)
    td, ta, equal = [], [], 0
    while len(td) < pairs:
        s, t = (int(i) for i in rng.choice(ids, 2, replace=False))
        t0 = time.perf_counter()
        try:
            pd_ = nx.dijkstra_path(g.graph, s, t, weight="cost")
        except nx.NetworkXNoPath:
            continue
        t1 = time.perf_counter()
        pa = nx.astar_path(g.graph, s, t, heuristic=heur, weight="cost")
        t2 = time.perf_counter()
        equal += abs(cost(pd_) - cost(pa)) < 1e-9
        td.append((t1 - t0) * 1e3)
        ta.append((t2 - t1) * 1e3)
    return {
        "nodes": len(ids),
        "pairs": pairs,
        "dijkstra_p50_ms": float(np.percentile(td, 50)),
        "dijkstra_p99_ms": float(np.percentile(td, 99)),
        "astar_p50_ms": float(np.percentile(ta, 50)),
        "astar_p99_ms": float(np.percentile(ta, 99)),
        "cost_equal_frac": equal / pairs,
    }


def run(sizes=(1000, 5000, 20000), pairs: int = 200, out: str = "results/litesim/x2/p1_e1.json") -> dict:
    rng = np.random.default_rng(0)
    res = {str(size): _bench_one(size, pairs, rng) for size in sizes}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/litesim/x2/p1_e1.json")
    ap.add_argument("--pairs", type=int, default=200)
    a = ap.parse_args()
    print(json.dumps(run(pairs=a.pairs, out=a.out), indent=2))
