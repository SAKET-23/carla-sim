"""Pick nominal CARLA start/goal routes (G2 Task 7 Step 2): 300-800 m (lane changes are smoothed, ECC-13), start/goal >= 50 m apart.

pick_routes.py --towns Town01,Town02,Town03_Opt,Town05 --n 10 --set train --seed 0 --out OUT.yaml
(then `--towns Town10HD --set town10hd`). `--length-m LO,HI` replaces the 300-800 m window; `--loop` picks a goal
within 15 m of the start, for the SLAM loop sequences; the route then runs start -> 2-3 via-points (spawn points 150-350 m
out, ~120 deg apart by bearing; written as `via: [[x, y, z], ...]`) -> goal, since the planner alone takes the direct path. Needs a CARLA server (CARLA_PORT honoured). The YAML entries match the
`{town, start: [x, y, z, yaw_deg], goal: [x, y, z]}` format of configs/scenarios/carla_routes.yaml.
"""

import argparse
import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

from hybrid_av.sim.carla_backend.client import CarlaSimConfig, connect
from hybrid_av.sim.carla_backend.scenario_setup import (
    ROUTE_RESOLUTION,
    route_lights,
    snap_start,
    trace_waypoints,
)

LENGTH_M = (300.0, 800.0)
MIN_SEPARATION_M = 50.0
MIN_FIRST_STOP_M = 30.0  # a light's stop line nearer the start is an unavoidable red-light infraction
MAX_ATTEMPTS = 400  # (start, goal) pairs tried per town
LOOP_CLOSE_M = 15.0  # --loop: the goal is a spawn point this close to the start
VIA_RING_M = (150.0, 350.0)  # --loop: via-points are spawn points this far from the start
VIA_SPREAD_DEG = 120.0  # ... spread this far apart in bearing
VIA_TRIES = 6  # via sets tried per (start, goal) pair


def _route_length(wps) -> float:
    locs = [w.transform.location for w in wps]
    return sum(math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) for a, b in itertools.pairwise(locs))


def _pairs(pts, loop: bool):
    """(start, goal) spawn-point pairs: consecutive ones, or with `loop` every other point within LOOP_CLOSE_M
    (nearest first: the nearest alone is usually the neighbouring lane, a route far too short for a loop)."""
    n = len(pts)
    if loop:
        dist = lambda a, b: math.dist((a.location.x, a.location.y), (b.location.x, b.location.y))
        for s in pts:
            near = [g for g in pts if g is not s and dist(s, g) <= LOOP_CLOSE_M]
            for g in sorted(near, key=lambda g: dist(s, g)):
                yield s, g
        return
    for k in range(min(MAX_ATTEMPTS, n * (n - 1))):
        yield pts[k % n], pts[(k % n + 1 + k // n) % n]


def _bearing(a, b) -> float:
    return math.atan2(b.location.y - a.location.y, b.location.x - a.location.x)


def _via_set(s, pts, rng):
    """2-3 spawn points on the VIA_RING_M ring around `s`, VIA_SPREAD_DEG apart in bearing (None: ring too sparse)."""
    ring = [
        p
        for p in pts
        if VIA_RING_M[0]
        <= math.dist((s.location.x, s.location.y), (p.location.x, p.location.y))
        <= VIA_RING_M[1]
    ]
    if not ring:
        return None
    first = rng.choice(ring)
    out = [first]
    for k in range(1, rng.choice((2, 3))):
        want = _bearing(s, first) + math.radians(VIA_SPREAD_DEG) * k
        out.append(min(ring, key=lambda p: abs(math.remainder(_bearing(s, p) - want, math.tau))))
    return out if len({id(p) for p in out}) == len(out) else None


def _u_turn(wps) -> bool:
    """True if a road is driven in both directions (lane ids of both signs on one road id)."""
    signs = {}
    for w in wps:
        signs.setdefault(w.road_id, set()).add((w.lane_id > 0) - (w.lane_id < 0))
    return any({1, -1} <= v for v in signs.values())


def town_routes(town: str, seed: int, length_m=LENGTH_M, loop: bool = False, rejected=None):
    """Yield accepted routes for one town, stopping after MAX_ATTEMPTS pairs; `rejected` (a Counter) counts why
    the others failed."""
    rejected = Counter() if rejected is None else rejected
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    _, world = connect(CarlaSimConfig(town=town))
    wmap = world.get_map()
    pts = list(wmap.get_spawn_points())
    random.Random(seed).shuffle(pts)
    planner = GlobalRoutePlanner(wmap, ROUTE_RESOLUTION)
    rng = random.Random(seed)
    for s, g in itertools.islice(_pairs(pts, loop), MAX_ATTEMPTS):
        if (
            not loop
            and math.dist((s.location.x, s.location.y), (g.location.x, g.location.y)) < MIN_SEPARATION_M
        ):
            rejected["separation"] += 1
            continue
        for _ in range(VIA_TRIES if loop else 1):  # a loop retries other via sets for the same pair
            via = _via_set(s, pts, rng) if loop else []
            if via is None:
                rejected["no_via"] += 1
                break
            try:  # the simulator's own checks (start snap; a leg the planner cannot trace)
                wps = trace_waypoints(
                    wmap,
                    [s.location.x, s.location.y, s.location.z, s.rotation.yaw],
                    [g.location.x, g.location.y, g.location.z],
                    planner=planner,
                    via=[[v.location.x, v.location.y, v.location.z] for v in via],
                )
            except (ValueError, RuntimeError):
                rejected["trace_failed" if via else "start_snap"] += 1
                continue
            if via and _u_turn(wps):
                rejected["u_turn"] += 1
                continue
            # stop signs are scenario controls (random route positions), not CARLA map objects: nothing to check
            if any(lo.stop_s < MIN_FIRST_STOP_M for lo in route_lights(world, wps)):
                rejected["first_stop"] += 1
                continue
            length = _route_length(wps)
            if not length_m[0] <= length <= length_m[1]:
                rejected["length_short" if length < length_m[0] else "length_long"] += 1
                continue
            r = lambda *v: [round(float(x), 2) for x in v]
            yield {
                "town": town,
                "start": r(*snap_start([s.location.x, s.location.y, s.location.z, s.rotation.yaw], wps)),
                "goal": r(g.location.x, g.location.y, g.location.z),
                **({"via": [r(v.location.x, v.location.y, v.location.z) for v in via]} if via else {}),
                "length_m": round(length, 2),
            }
            break


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--towns", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--length-m", type=lambda v: tuple(float(x) for x in v.split(",")), default=LENGTH_M)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    why = {t: Counter() for t in a.towns.split(",")}
    gens = {t: town_routes(t, a.seed, a.length_m, a.loop, why[t]) for t in why}
    routes = []
    while gens and len(routes) < a.n:  # round-robin; a town drops out when its attempts run out
        for t in list(gens):
            r = next(gens[t], None)
            if r is None:
                del gens[t]
            elif len(routes) < a.n:
                routes.append(r)
                print(f"{r['town']} start={r['start']} goal={r['goal']} length={r['length_m']} m")
    a.out.write_text(yaml.safe_dump({"set": a.set_name, "routes": routes}, sort_keys=False))
    if len(routes) < a.n:
        towns = a.towns.split(",")
        share = math.ceil(a.n / len(towns))  # a town is short if it gave less than its fair share
        short = [t for t in towns if sum(r["town"] == t for r in routes) < share]
        print(
            f"only {len(routes)}/{a.n} routes found; towns that ran short: {', '.join(short)}; "
            f"rejected: { {t: dict(why[t]) for t in short} }",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
