"""List what the `site:` route entries of carla_routes.yaml resolve to on a town (needs a CARLA server).

find_maneuver_sites.py --town Town04_Opt --site highway [--max 5] [--dry-run]
find_maneuver_sites.py --town Town03_Opt --site left_turn
CarlaSim takes the first match at reset (scenario_setup.resolve_site); this prints up to --max of them as carla_routes.yaml
start/goal lines, so the choice can be checked against the map and pinned if wanted. --dry-run prints the plan and exits.
"""

import argparse
import itertools

SITES = ("highway", "left_turn")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--town", required=True)
    ap.add_argument("--site", choices=SITES, required=True)
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no CARLA)")
    a = ap.parse_args(argv)
    print(f"plan: load {a.town}, list up to {a.max} {a.site} sites (first = what a run uses)")
    if a.dry_run:
        return 0
    from hybrid_av.sim.carla_backend.client import CarlaSimConfig, connect
    from hybrid_av.sim.carla_backend.scenario_setup import highway_sites, left_turn_sites

    _, world = connect(CarlaSimConfig(town=a.town))
    wmap = world.get_map()
    sites = highway_sites(wmap) if a.site == "highway" else left_turn_sites(world, wmap)
    found = 0
    for found, s in enumerate(itertools.islice(sites, a.max), 1):
        print(
            f"- town: {a.town}\n  start: {[round(v, 2) for v in s['start']]}\n  goal: {[round(v, 2) for v in s['goal']]}"
        )
    if not found:
        print(f"no {a.site} site on {a.town}")
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
