"""Export the lane graph of a loaded CARLA town: export_lane_graph.py --town Town03_Opt --out maps/Town03_Opt.lanegraph.json

Needs a CARLA server (CARLA_PORT honoured); `carla` is imported only inside main()."""

import argparse
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--town", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spacing", type=float, default=2.0)
    a = ap.parse_args()
    import carla

    from hybrid_av.sim.carla_backend.lane_graph import lane_graph_from_carla

    client = carla.Client("localhost", int(os.environ.get("CARLA_PORT", "2000")))
    client.set_timeout(60.0)
    world = client.load_world(a.town)
    g = lane_graph_from_carla(world.get_map(), a.spacing)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    g.to_json(str(a.out))
    print(f"{a.town}: {len(g.segments)} segments, {g.graph.number_of_edges()} edges -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
