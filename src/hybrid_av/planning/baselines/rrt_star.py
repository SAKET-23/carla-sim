"""RRT* (Karaman & Frazzoli 2011) and informed RRT* (Gammell 2014) with Dubins steering (forward-only bicycle).
Nodes are poses; edges are Dubins paths of at most `step` m. Euclidean nearest / near sets (shortcut: not
Dubins-metric neighbours). `info["best"]` holds the best start-to-goal cost after each iteration."""

import time

import numpy as np

from hybrid_av.planning.baselines.dubins import dubins_length, dubins_sample
from hybrid_av.planning.baselines.scene import R_MIN, Plan, Scene


def rrt_star(scene: Scene, iters=1500, seed=0, informed=False, step=6.0, margin=0.3, start=None) -> Plan:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    start, goal = np.array(start or scene.start, float), np.array(scene.goal, float)
    (x0, x1), (y0, y1) = scene.xlim, scene.ylim
    Q, cost, parent, edge = [start], [0.0], [-1], [np.array([start])]
    kids: list[list[int]] = [[]]
    gcon: dict[int, np.ndarray] = {}  # node -> collision-free Dubins shot to the goal
    trace, bests, c_best, t_first, c_min = [], [], np.inf, None, np.hypot(*(goal[:2] - start[:2]))

    def sample():
        if rng.random() < 0.1:
            return goal.copy()
        if informed and np.isfinite(c_best):
            while True:  # uniform in the ellipse with foci start / goal, transverse axis c_best
                a, b = c_best / 2, np.sqrt(max(c_best**2 - c_min**2, 1e-9)) / 2
                u = rng.uniform(-1, 1, 2)
                if u @ u > 1:
                    continue
                th = np.arctan2(*(goal[:2] - start[:2])[::-1])
                c, s = np.cos(th), np.sin(th)
                p = (start[:2] + goal[:2]) / 2 + np.array(
                    [c * a * u[0] - s * b * u[1], s * a * u[0] + c * b * u[1]]
                )
                if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                    return np.r_[p, rng.uniform(-np.pi, np.pi)]
        while True:
            z = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-np.pi, np.pi)])
            i, j, _ = scene.cell(z[0], z[1])
            if scene.dist[i, j] > margin + 1.0:  # sample free space only (1 m ~ footprint half-width)
                return z

    def link(i, q):  # collision-free Dubins edge from node i to pose q: (poses, length) or None
        e = dubins_sample(Q[i], q, R_MIN)
        return None if e is None or not scene.free(e, margin) else (e, dubins_length(Q[i], q, R_MIN))

    for it in range(iters):
        z = sample()
        xy = np.array([q[:2] for q in Q])
        near_i = int(np.argmin(((xy - z[:2]) ** 2).sum(1)))
        e = dubins_sample(Q[near_i], z, R_MIN, max_len=step)
        if e is not None and scene.free(e[1:], margin):
            new, nv = e[-1], len(Q)
            r = min(30.0 * np.sqrt(np.log(nv + 1) / (nv + 1)) * 2, 2 * step)
            near = [int(j) for j in np.flatnonzero(((xy - new[:2]) ** 2).sum(1) <= r * r)][:15]
            best = None  # best parent: (cost, parent, poses)
            for j in {near_i, *near}:
                ln = dubins_length(Q[j], new, R_MIN)
                if best is None or cost[j] + ln < best[0]:
                    ed = e if j == near_i else dubins_sample(Q[j], new, R_MIN)
                    if ed is not None and scene.free(ed[1:], margin):
                        best = (cost[j] + ln, j, ed)
            if best is not None:
                (
                    Q.append(new),
                    cost.append(best[0]),
                    parent.append(best[1]),
                    edge.append(best[2]),
                    kids.append([]),
                )
                kids[best[1]].append(nv)
                trace.append((best[2][:, :2], time.perf_counter() - t0))
                for j in near:  # rewire
                    if j == best[1] or j == 0:
                        continue
                    ln = dubins_length(new, Q[j], R_MIN)
                    if cost[nv] + ln < cost[j]:
                        ed = dubins_sample(new, Q[j], R_MIN)
                        if ed is not None and scene.free(ed[1:], margin):
                            kids[parent[j]].remove(j)
                            parent[j], edge[j] = nv, ed
                            kids[nv].append(j)
                            d, stack = cost[nv] + ln - cost[j], [j]
                            while stack:  # propagate the cost drop to the subtree
                                k = stack.pop()
                                cost[k] += d
                                stack += kids[k]
                if np.hypot(*(new[:2] - goal[:2])) < 3 * step:
                    shot = dubins_sample(new, goal, R_MIN)
                    if shot is not None and scene.free(shot[1:], margin):
                        gcon[nv] = shot
        if gcon:
            c_best = min(c_best, min(cost[k] + dubins_length(Q[k], goal, R_MIN) for k in gcon))
            t_first = t_first or time.perf_counter() - t0
        bests.append(c_best)
    if not gcon:
        return Plan(None, time.perf_counter() - t0, len(Q), trace, info={"best": bests, "t_first": t_first})
    k = min(gcon, key=lambda k: cost[k] + dubins_length(Q[k], goal, R_MIN))
    segs, j = [gcon[k]], k
    while j >= 0:
        segs.append(edge[j])
        j = parent[j]
    return Plan(
        np.concatenate(segs[::-1]),
        time.perf_counter() - t0,
        len(Q),
        trace,
        info={"best": bests, "t_first": t_first},
    )
