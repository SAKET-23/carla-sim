"""Our GlobalPlanner against CARLA's GlobalRoutePlanner on random destinations (X2 B2).

compare_grp.py --towns Town01,Town03_Opt,Town04 --n 50 --seed 0 --graphs /workspace/maps --out results/carla/x2/p1_e8.json
Per town: how many destinations each planner reaches, the ratio of our route length to GRP's, our lane-change count.
Needs a CARLA server (CARLA_PORT honoured); `carla` is imported only inside main()."""

import argparse
import itertools
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from hybrid_av.planning.global_planner import GlobalPlanner
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.sim.carla_backend.convert import loc_to_lib, yaw_to_lib


def compare(town: str, spawn_points, graph: LaneGraph, grp_route, n: int, seed: int) -> dict:
    """`grp_route(start_transform, goal_transform)` returns GRP waypoints (or (waypoint, option) pairs), [] if none."""
    rng, planner = random.Random(seed), GlobalPlanner(graph)
    ratios, changes, n_both, n_ours_none, n_grp_none = [], [], 0, 0, 0
    for _ in range(n):
        a, b = rng.sample(list(spawn_points), 2)
        wps = [w[0] if isinstance(w, tuple) else w for w in grp_route(a, b)]
        xy = [(w.transform.location.x, w.transform.location.y) for w in wps]
        grp_len = sum(math.dist(p, q) for p, q in itertools.pairwise(xy))
        x, y, _ = loc_to_lib(a.location.x, a.location.y, 0.0)
        gx, gy, _ = loc_to_lib(b.location.x, b.location.y, 0.0)
        plan = planner.plan(x, y, yaw_to_lib(a.rotation.yaw), (gx, gy))
        n_grp_none += grp_len <= 0.0
        n_ours_none += plan is None
        if plan is not None and grp_len > 0.0:
            n_both += 1
            ratios.append(plan.route.length / grp_len)
            changes.append(sum(c.startswith("lane_change") for c in plan.cues))
    q = lambda p: float(np.percentile(ratios, p)) if ratios else None
    return {
        "town": town,
        "n": n,
        "n_both": n_both,
        "n_ours_none": n_ours_none,
        "n_grp_none": n_grp_none,
        "length_ratio_median": q(50),
        "length_ratio_p90": q(90),
        "lane_changes_ours_mean": float(np.mean(changes)) if changes else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--towns", required=True, help="comma separated")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--graphs", type=Path, required=True, help="directory of <town>.lanegraph.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import carla
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    client = carla.Client("localhost", int(os.environ.get("CARLA_PORT", "2000")))
    client.set_timeout(60.0)
    out = {}
    for town in a.towns.split(","):
        world = client.load_world(town)
        grp = GlobalRoutePlanner(world.get_map(), 2.0)
        graph = LaneGraph.from_json(str(a.graphs / f"{town}.lanegraph.json"))
        out[town] = compare(
            town,
            world.get_map().get_spawn_points(),
            graph,
            lambda s, g, grp=grp: grp.trace_route(s.location, g.location),
            a.n,
            a.seed,
        )
        print(out[town])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
