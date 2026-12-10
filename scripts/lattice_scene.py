"""Drive the Frenet lattice receding-horizon through a lane scene (static obstacles as a costmap)."""

import time

import numpy as np

from hybrid_av.planning.baselines.scene import P, Plan, Scene
from hybrid_av.planning.lattice import REASONS, FrenetPlanner
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import (
    Costmap,
    EgoState,
    LanePlan,
    Maneuver,
    OddStatus,
    TrafficContext,
    TrafficLightState,
)

V = 5.0


def lattice_plan(scene: Scene, start=None, margin_cells=1, max_iter=40) -> Plan:
    """Re-plan every 1 s, follow the first second of the chosen trajectory. Route = the straight lane centre."""
    x0, y0, psi0 = start or scene.start
    ry = scene.route_y
    route = RouteBuilder.straight(scene.goal[0] + 20.0, 8.0)
    # costmap in the route frame (y shifted by ry), obstacles dilated by margin_cells
    occ = scene.occ
    from scipy.ndimage import binary_dilation

    cost = (binary_dilation(occ, iterations=margin_cells) * 254).astype(np.uint8)
    zero = np.zeros(occ.shape, np.float32)
    cm = Costmap(cost, np.zeros(occ.shape, bool), zero, zero, 0.25, (scene.xlim[0], scene.ylim[0] - ry), 0.0)
    ctx = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 8.0, 3.5, 0.0, 1.0)
    plan = LanePlan((1,), route, ("follow",), (route.x[-1], route.y[-1]), ())
    pl = FrenetPlanner(P)
    man = Maneuver("LANE_FOLLOW", 1, V, None, allow_leave_lane=True)
    ego = np.array([x0, y0 - ry, psi0, V])
    pts, trace, nodes, t_run = [np.array([ego[0], ego[1] + ry, ego[2]])], [], 0, 0.0
    ok, reasons = False, {}
    for k in range(max_iter):
        w = WorldModel(
            EgoState(float(k), *ego[:3], ego[3], 0.0, 0.0, 0.0),
            plan,
            1,
            (),
            (),
            cm,
            ctx,
            1.0,
            OddStatus(True, (), 1.0, 0.0),
        )
        t1 = time.perf_counter()
        tr = pl.plan(w, man, float(k))
        t_run += time.perf_counter() - t1
        L = pl.last
        alive = np.flatnonzero(L.reason == 0)
        nodes += len(L.reason)
        trace += [(np.c_[L.x[i], L.y[i] + ry][::4], t_run) for i in alive[:: max(1, len(alive) // 40)]]
        if tr.status != "ok":
            reasons = {REASONS[r]: int((L.reason == r).sum()) for r in set(L.reason)}
            break
        sl = slice(1, 11)
        pts += list(np.c_[tr.x[sl], tr.y[sl] + ry, tr.psi[sl]])
        ego = np.array([tr.x[10], tr.y[10], tr.psi[10], max(tr.v[10], 1.0)])
        if ego[0] >= scene.goal[0] - 1.0:
            ok = True
            break
    path = np.array(pts)
    if ok:
        path = path[: int(np.argmax(path[:, 0] >= scene.goal[0] - 0.4)) + 1]
    return Plan(path if ok else None, t_run, nodes, trace, info={"trail": path, "reasons": reasons})
