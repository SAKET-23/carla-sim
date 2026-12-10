"""Artificial potential field (Khatib 1986): attraction to the goal plus repulsion inside `rho0` of an obstacle
(distance and its gradient come from the scene's distance transform). The classic field has local minima
(U-shaped obstacle): the run is flagged `stuck`. `tangential=True` adds a rotational component to the repulsion
(sign committed at the first obstacle contact); on a stall (up to `escapes` times) it drops a virtual obstacle
at that spot and random-walks briefly, so the field itself changes and the minimum is left.
Point robot of radius R_V: not curvature-limited, so paths are checked, not guaranteed, feasible."""

import time

import numpy as np

from hybrid_av.planning.baselines.scene import Plan, Scene

R_V, RHO0, K_A, K_R, STEP = 1.2, 3.5, 1.0, 0.5, 0.3
VK, VR = 4.0, 10.0  # virtual obstacle strength, radius


def potential_field(scene: Scene, tangential=False, max_steps=1500, start=None, seed=0, escapes=0) -> Plan:
    t0 = time.perf_counter()
    p = np.array((start or scene.start)[:2], float)
    goal = np.array(scene.goal[:2], float)
    path, trace, sign, virt = [p.copy()], [], 0.0, []
    stuck, rng, walk, quiet = False, np.random.default_rng(seed), 0, 0
    for n in range(max_steps):
        if np.hypot(*(goal - p)) < 0.5:
            break
        i, j, ok = scene.cell(*p)
        if not ok:
            break
        f = K_A * (goal - p) / max(np.hypot(*(goal - p)), 1e-9)  # unit attraction (no runaway far from goal)
        d = max(scene.dist[i, j] - R_V, 0.05)
        if d < RHO0 - R_V:
            n_hat = np.array([scene.gx[i, j], scene.gy[i, j]])  # away from the obstacle
            fr = K_R * (1 / d - 1 / (RHO0 - R_V)) / d**2 * n_hat
            if tangential:
                if sign == 0.0:
                    sign = 1.0 if n_hat[0] * (goal - p)[1] - n_hat[1] * (goal - p)[0] >= 0 else -1.0
                fr = fr + sign * np.array([-fr[1], fr[0]])
            f = f + np.clip(fr, -3, 3)
        for v in virt:  # virtual obstacles at earlier stuck points push the robot out of the minimum
            dv = p - v
            nv = max(np.hypot(*dv), 1e-6)
            f = f + VK * max(0.0, 1 - nv / VR) * dv / nv
        if walk:  # random-walk escape: a few steps in a random direction, repulsion still active
            walk -= 1
            a = rng.uniform(-np.pi, np.pi)
            f = f / max(np.hypot(*f), 1e-9) + 2 * np.array([np.cos(a), np.sin(a)])
        q = p + STEP * f / max(np.hypot(*f), 1e-9)
        trace.append((np.array([p, q]), time.perf_counter() - t0))
        p = q
        path.append(p.copy())
        if n >= max(60, quiet) and np.hypot(*(p - path[-60])) < 1.0:  # no progress in 60 steps (18 m)
            if escapes <= 0:
                stuck = True
                break
            escapes, walk, quiet = escapes - 1, 20, n + 100
            virt.append(p.copy())
    path = np.array(path)
    ok = np.hypot(*(p - goal)) < 0.5
    h = np.arctan2(*np.diff(path, axis=0).T[::-1]) if len(path) > 1 else np.zeros(1)
    if len(path) > 12:  # moving average (3.6 m), ends pinned: a car cannot follow the raw zig-zag
        k = np.ones(9) / 9
        sm = np.c_[[np.convolve(np.pad(path[:, c], 4, mode="edge"), k, "valid") for c in (0, 1)]].T
        path = np.r_[path[:1], sm[1:-1], path[-1:]]
        h = np.arctan2(*np.diff(path, axis=0).T[::-1])
    out = np.c_[path[1:], h] if len(path) > 1 else None
    return Plan(
        out if ok else None,
        time.perf_counter() - t0,
        len(trace),
        trace,
        stuck=stuck,
        info={"end": p, "reached": ok, "trail": out},
    )
