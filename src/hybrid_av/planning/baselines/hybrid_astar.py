"""Hybrid A* (Dolgov 2008): A* over (x, y, psi) cells, children from exact bicycle arcs (forward only),
Dubins-length heuristic and an analytic Dubins shot to the goal. Baseline: no reverse, no obstacle-aware heuristic."""

import heapq
import time

import numpy as np

from hybrid_av.planning.baselines.dubins import dubins_length, dubins_sample
from hybrid_av.planning.baselines.scene import KAPPA_MAX, R_MIN, Plan, Scene

_STEP, _XY, _NH = 1.5, 1.0, 24  # arc length per expansion, cell size, heading bins
_STEER = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * KAPPA_MAX


def _arc(q, k, n=7):
    s = np.linspace(0, _STEP, n)
    if k == 0:
        return np.c_[q[0] + s * np.cos(q[2]), q[1] + s * np.sin(q[2]), np.full(n, q[2])]
    h = q[2] + k * s
    return np.c_[q[0] + (np.sin(h) - np.sin(q[2])) / k, q[1] - (np.cos(h) - np.cos(q[2])) / k, h]


def _key(q):
    return round(q[0] / _XY), round(q[1] / _XY), round((q[2] % (2 * np.pi)) / (2 * np.pi / _NH)) % _NH


def hybrid_astar(scene: Scene, start=None, margin=0.3, max_nodes=20000, shot_every=5) -> Plan:
    t0 = time.perf_counter()
    start, goal = tuple(start or scene.start), scene.goal
    h = lambda q: dubins_length(q, goal, R_MIN)
    ents = [(0.0, -1, np.array([start]))]  # (g, parent entry, poses leading here)
    gbest = {_key(start): 0.0}
    pq, trace, n = [(h(start), 0, 0)], [], 0
    best, closed, seen = None, None, set()
    while pq and n < max_nodes:
        _, _, i = heapq.heappop(pq)
        g, _, arc0 = ents[i]
        q = arc0[-1]
        if _key(q) in seen:
            continue
        seen.add(_key(q))
        n += 1
        if n % shot_every == 1 or h(q) < 10:  # analytic expansion: Dubins straight to the goal
            shot = dubins_sample(q, goal, R_MIN)
            if shot is not None and scene.free(shot, margin):
                closed, best = i, shot
                trace.append((shot[:, :2], time.perf_counter() - t0))
                break
        for kap in _STEER:
            arc = _arc(q, kap)
            if not scene.free(arc[1:], margin):
                continue
            c = g + _STEP * (1 + 0.1 * abs(kap) / KAPPA_MAX + 0.05 * (kap != 0))
            kk = _key(arc[-1])
            if kk in seen or gbest.get(kk, np.inf) <= c:
                continue
            gbest[kk] = c
            ents.append((c, i, arc))
            heapq.heappush(pq, (c + h(arc[-1]), len(ents), len(ents) - 1))
            trace.append((arc[:, :2], time.perf_counter() - t0))
    if best is None:
        return Plan(None, time.perf_counter() - t0, n, trace)
    segs = [best]
    while closed >= 0:
        segs.append(ents[closed][2])
        closed = ents[closed][1]
    return Plan(np.concatenate(segs[::-1]), time.perf_counter() - t0, n, trace)
