"""P3-E5: Frenet lattice compute time. Writes results/litesim/x2/p3_e5.json."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hybrid_av.planning.lattice import FrenetPlanner, LatticeConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import (
    EgoState,
    Hypothesis,
    LanePlan,
    Maneuver,
    ObjectClass,
    OddStatus,
    PredictedObject,
    TrafficContext,
    TrafficLightState,
)
from hybrid_av.vehicle.params import VehicleParams

_T31 = np.arange(31) * 0.1
# (d_offsets, v_fracs) per requested candidate count; two T values, so count = 4 * len(d) * len(v)
_GRIDS = {100: (5, 5), 300: (5, 15), 1000: (10, 25)}


def _world(n_obj: int) -> WorldModel:
    route = RouteBuilder.straight(400.0, 15.0)
    preds = (
        tuple(  # in the neighbouring lanes, so no lead and no rejection by the lane-keeping candidates alone
            PredictedObject(
                i,
                ObjectClass.CAR,
                (4.5, 1.9, 1.5),
                (
                    Hypothesis(
                        1.0,
                        40.0 + 12.0 * i + 2.0 * _T31,
                        np.full(31, 3.5 * (-1) ** i),
                        np.zeros(31),
                        np.zeros(31),
                    ),
                ),
            )
            for i in range(n_obj)
        )
    )
    ctx = TrafficContext(TrafficLightState.NONE, np.inf, np.inf, np.inf, 15.0, 3.5, 0.0, 1.0)
    plan = LanePlan((1,), route, ("follow",), (400.0, 0.0), ())
    return WorldModel(
        EgoState(0.0, 20.0, 0.0, 0.0, 10.0, 0.0, 0.0),
        plan,
        1,
        (),
        preds,
        None,
        ctx,
        1.0,
        OddStatus(True, (), 1.0, 0.0),
    )


def _bench_one(count: int, n_obj: int, reps: int) -> dict:
    nd, nv = _GRIDS[count]
    cfg = LatticeConfig(
        d_offsets=tuple(np.linspace(-1.0, 1.0, nd)),
        T_set=(2.0, 3.0),
        v_fracs=tuple(np.linspace(0.0, 1.0, nv)),
    )
    p, w, m = FrenetPlanner(VehicleParams(), cfg), _world(n_obj), Maneuver("LANE_FOLLOW", 1, 10.0, None)
    p.plan(w, m, 0.0)
    n = p.last.x.shape[0]
    ts = []
    for _ in range(reps):
        p.reset()
        t = time.perf_counter()
        p.plan(w, m, 0.0)
        ts.append((time.perf_counter() - t) * 1e3)
    return {
        "candidates": n,
        "objects": n_obj,
        "p50_ms": float(np.percentile(ts, 50)),
        "p99_ms": float(np.percentile(ts, 99)),
    }


def run(
    counts=(100, 300, 1000), objects=(0, 4, 8), reps: int = 50, out: str = "results/litesim/x2/p3_e5.json"
) -> dict:
    res = {f"{c}x{o}": _bench_one(c, o, reps) for c in counts for o in objects}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/litesim/x2/p3_e5.json")
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()
    print(json.dumps(run(reps=a.reps, out=a.out), indent=2))
