"""D3: side margin past obstacles. r_inscribed = ego half-width + margin, swept over four families in LiteSim.

Frenet stack on the local costmap (mapping "local"). Cone row: the A17 scenario (cones 0.5 m, lateral drawn per seed
0.7-1.1 m), costmap only (empty tracker). The other families see ground-truth objects as constant-velocity predictions
beside the costmap. Pre-stated criterion: the largest margin with no pass-rate loss against the 1.0 baseline in any family,
and minimum edge gap (all families, all static obstacles) >= margin - 0.05 m. Margin 0.05 is the baseline (r_inscribed 1.0)."""

import argparse
import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_av.config import load_dataclass
from hybrid_av.eval.runner import run_episode
from hybrid_av.mapping.config import MappingConfig
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ConstantAction, ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.pass_rules import PASS_RULES, rule_input
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

HALF = VehicleParams().width / 2
MARGINS = (0.05, 0.1, 0.2, 0.3)  # 0.05 = the shipped r_inscribed 1.0
FAMILIES = {
    "cone_row": range(10),
    "construction_bypass": range(50000, 50012),
    "stopped_vehicle": range(12),
    "nominal": range(20),
}


class NoTracks:
    """Empty tracker stand-in (the stack only calls track_details()): the planner sees the costmap only."""

    def track_details(self):
        return []


def cone_scenario(seed: int) -> Scenario:
    lat = float(np.random.default_rng(seed).uniform(0.7, 1.1))
    cones = tuple(
        ScriptedActor(
            i + 1, ObjectClass.CAR, "static_obstacle",
            {"s": 40.0 + 3.0 * i, "lateral": lat, "length": 0.5, "width": 0.5},
        )
        for i in range(5)
    )  # fmt: skip
    return Scenario(
        "construction",
        seed,
        RouteBuilder.straight(150, 13.89),
        None,
        (),
        1.0,
        cones,
        (),
        (),
        30.0,
        8.0,
        0.0,
        (0, 0),
    )


def scenario(family: str, seed: int) -> Scenario:
    return cone_scenario(seed) if family == "cone_row" else make_scenario(family, seed)


def stack_for(family: str, scn: Scenario, margin: float) -> AutonomyStack:
    cfg = replace(MappingConfig(), r_inscribed=round(HALF + margin, 3))
    st = AutonomyStack(
        VehicleParams(), LongitudinalMap(),
        load_dataclass(MPCConfig, ROOT / "configs/mpc/frenet.yaml"), ReferenceConfig(), "frenet",
        load_dataclass(LatticeConfig, ROOT / "configs/planning/frenet.yaml"),
        mapping="local", tracker=NoTracks() if family == "cone_row" else None, map_cfg=cfg,
    )  # fmt: skip
    st.reset(scn.route, scn.lanes)
    return st


def min_edge_gap(tr: dict, scn: Scenario) -> float:
    """Smallest edge-to-edge distance from the ego box to any static obstacle over the episode (m)."""
    length, width, off = tr["ego_box"]
    cx, cy = tr["x"] + off * np.cos(tr["psi"]), tr["y"] + off * np.sin(tr["psi"])
    best = np.inf
    for a in scn.actors:
        if a.kind not in ("parked", "static_obstacle"):
            continue
        dx, dy = tr[f"act{a.id}_x"] - cx, tr[f"act{a.id}_y"] - cy
        u, w = (
            np.cos(tr["psi"]) * dx + np.sin(tr["psi"]) * dy,
            -np.sin(tr["psi"]) * dx + np.cos(tr["psi"]) * dy,
        )
        yaw = tr[f"act{a.id}_yaw"] - tr["psi"]
        el, ew = a.params["length"], a.params["width"]
        eu = np.abs(np.cos(yaw)) * el / 2 + np.abs(np.sin(yaw)) * ew / 2
        ev = np.abs(np.sin(yaw)) * el / 2 + np.abs(np.cos(yaw)) * ew / 2
        gap = np.hypot(
            np.maximum(np.abs(u) - length / 2 - eu, 0.0), np.maximum(np.abs(w) - width / 2 - ev, 0.0)
        )
        best = min(best, float(np.nanmin(gap)))
    return best


def episode(args, keep_trace=False) -> dict:
    family, seed, margin = args
    scn = scenario(family, seed)
    p, lm = VehicleParams(), LongitudinalMap()
    res = run_episode(LiteSim(p, lm), scn, stack_for(family, scn, margin),
        ConstantAction() if family == "cone_row" else ExpertPolicy())  # fmt: skip
    hits = sum(v for k, v in res.infractions.items() if k.startswith("collision"))
    if family in ("construction_bypass", "stopped_vehicle"):
        ok = bool(PASS_RULES[family](rule_input(scn, res)))
    else:
        ok = hits == 0 and res.route_completion >= 0.999
    row = {
        "family": family, "seed": seed, "margin": margin, "passed": ok, "hits": hits,
        "completion": res.route_completion, "gap": min_edge_gap(res.trace, scn),
    }  # fmt: skip
    return (row, res, scn) if keep_trace else row


def media(row: dict, out: Path, margin: float) -> None:
    from decision_media import save_media

    _, res, scn = episode((row["family"], row["seed"], margin), keep_trace=True)
    tr = res.trace
    ids = [a.id for a in scn.actors if a.kind in ("parked", "static_obstacle")]
    hit = int(np.argmax(tr["infraction"] > 0)) if (tr["infraction"] > 0).any() else len(tr["t"]) - 1
    near = np.nanmin([np.hypot(tr[f"act{i}_x"] - tr["x"], tr[f"act{i}_y"] - tr["y"]) for i in ids], axis=0)
    k = int(np.nanargmin(near)) if not (tr["infraction"] > 0).any() else hit
    save_media(
        tr, out, k, res.infractions,
        {
            "speed": (tr["vx"], "m/s"),
            "lateral offset from the route": (tr["y"] if row["family"] != "nominal" else tr["cross_track"], "m"),
            "centre distance to the nearest static obstacle": (near, "m"),
        },
    )  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/x3/mapping/d3_side_margin.json")
    ap.add_argument(
        "--media", type=Path, help="render the worst-gap and a typical passing case of the chosen margin"
    )
    ap.add_argument("--chosen", type=float, default=0.3, help="--media: the margin to render")
    a = ap.parse_args()
    if a.media:
        rows = [
            r
            for r in json.loads(a.out.read_text())["rows"]
            if r["margin"] == a.chosen and r["family"] != "nominal"
        ]
        rows.sort(key=lambda r: r["gap"])
        passing = [r for r in rows if r["passed"] and r["gap"] < 5]
        media(rows[0], a.media / "worst", a.chosen)
        media(passing[len(passing) // 2], a.media / "typical", a.chosen)
        return
    jobs = [(f, s, m) for m in MARGINS for f, seeds in FAMILIES.items() for s in seeds]
    with Pool(8) as pool:
        rows = pool.map(episode, jobs, chunksize=1)
    summary = {}
    for m in MARGINS:
        summary[str(m)] = {
            "r_inscribed": round(HALF + m, 3),
            "pass": {
                f: sum(r["passed"] for r in rows if r["family"] == f and r["margin"] == m) for f in FAMILIES
            },
            "min_gap": {
                f: min(r["gap"] for r in rows if r["family"] == f and r["margin"] == m) for f in FAMILIES
            },
        }
        s = summary[str(m)]
        s["no_loss"] = all(s["pass"][f] >= summary[str(MARGINS[0])]["pass"][f] for f in FAMILIES)
        s["gap_ok"] = min(s["min_gap"].values()) >= m - 0.05
        s["qualifies"] = s["no_loss"] and s["gap_ok"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
