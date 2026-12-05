"""D2: AEB arc limit. Tight-curve threat cases (closed loop) and false triggers on nominal seeds 0-49, per arc limit.

Pre-stated criteria (written before any run): a limit passes iff 0 missed unavoidable threats AND 0 false triggers.
Unavoidable = the oracle (full brake from tick 0 on perfect information) still hits. Missed = AEB never engaged before
the impact, or its impact speed exceeds the oracle's by more than 1 m/s (two persistence ticks cost about 0.5 m/s). An
earlier draft of this rule ("above half the no-brake impact speed") was dropped before choosing: it flagged cases where
AEB engaged on tick 1 and matched the oracle, because the impact is then physics, not a miss. Several passing limits:
the median of them.
`--method` runs the same cases with the planned-route path check (`aeb_route`) instead of the steering arc."""

import argparse
import json
import math
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_av.eval.runner import POLICY_PERIOD
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.safety.aeb import (
    AebConfig,
    AebState,
    aeb,
    full_brake_decel,
    objects_from_ground_truth,
    objects_from_route,
)
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ActuatorCommand, ObjectClass, PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap, brake_for
from hybrid_av.vehicle.params import VehicleParams

LIMITS = (0.3, 0.5, 0.8, 1.2, math.inf)
RADII, A_LAT, KS, SIGNS = (15.0, 25.0, 40.0), (4.0, 6.0, 8.0), (0.4, 0.6, 0.8, 1.0, 1.3), (1, -1)
MIN_THETA = 0.55  # rad: the car's near edge must lie beyond the 0.5 rad trusted by the original limit


def cases() -> list[dict]:
    lm, out = LongitudinalMap(), []
    for R in RADII:
        for a in A_LAT:
            v = math.sqrt(a * R)
            for k in KS:
                gap = k * v * v / (2 * full_brake_decel(lm))
                if (gap + 1.7) / R > MIN_THETA:
                    out += [{"R": R, "sign": s, "v": v, "k": k, "gap": gap} for s in SIGNS]
    return out


def run_case(args) -> dict:
    """One closed-loop episode. mode: 'none' (no AEB), 'oracle' (full brake from tick 0), or an arc limit."""
    c, mode = args
    p, lm, cfg = VehicleParams(), LongitudinalMap(), AebConfig()
    if isinstance(mode, float):
        cfg = replace(cfg, arc_rad=mode)
    route = RouteBuilder.arc(c["R"], c["sign"] * 2.0, c["v"])
    box = ScriptedActor(
        1,
        ObjectClass.CAR,
        "static_obstacle",
        {"s": 1.7 + c["gap"] + 2.0, "lateral": 0.0, "length": 4.0, "width": 1.9},
    )
    sim = LiteSim(p, lm)
    obs = sim.reset(Scenario("aeb_curve", 0, route, None, (), 1.0, (box,), (), (), 60.0, c["v"]))
    st = AutonomyStack(p, lm, MPCConfig(), ReferenceConfig())
    st.reset(route)
    state, first, impact, act, tr = AebState(), None, 0.0, PolicyAction(1.0, 0.0, 0.0), []
    for k in range(400):
        blind = replace(obs, objects=())
        f = st.features(blind)
        out = st.act(blind, act, f)
        cmd, eng = out.command, False
        if mode == "oracle":
            cmd, eng = ActuatorCommand(out.command.steer, 0.0, brake_for(lm, full_brake_decel(lm))), True
        elif mode == "route":
            objs = objects_from_route(obs.ego, obs.objects, route, f.route_s)
            eng, b, state = aeb(objs, obs.ego.vx, 1.0, state, cfg)
            cmd = ActuatorCommand(out.command.steer, 0.0, b) if eng else cmd
        elif mode != "none":
            objs = objects_from_ground_truth(obs.ego, obs.objects, cfg)
            eng, b, state = aeb(objs, obs.ego.vx, 1.0, state, cfg, out.control.delta)
            if eng:
                cmd = ActuatorCommand(out.command.steer, 0.0, b)
        if eng and first is None:
            first = k * sim.dt
        tr.append((obs.ego.t, obs.ego.x, obs.ego.y, obs.ego.vx, float(eng), out.control.delta))
        obs, info = sim.step(cmd)
        if info.collision != "none":
            impact = obs.ego.vx
            break
        if obs.ego.vx < 0.05 or info.route_completed:
            break
    return {"impact": float(impact), "engaged_t": first, "trace": np.array(tr), "obstacle": [box.params["s"]]}


def classify(rows: dict) -> dict:
    """rows: mode -> result of one case. Verdict per limit."""
    unavoid = rows["oracle"]["impact"] > 0
    out = {"unavoidable": unavoid, "none": rows["none"]["impact"], "oracle": rows["oracle"]["impact"]}
    for m, r in rows.items():
        if m in ("none", "oracle"):
            continue
        out[str(m)] = {
            "impact": r["impact"],
            "engaged_t": r["engaged_t"],
            "missed": bool(
                unavoid and (r["engaged_t"] is None or r["impact"] > rows["oracle"]["impact"] + 1.0)
            ),
            "excess": r["impact"] - rows["oracle"]["impact"],
            "hit_avoidable": bool(not unavoid and r["impact"] > 0),
        }
    return out


def nominal(args) -> dict:
    """Monitor only: AEB on noisy ground-truth objects along a nominal LiteSim route (as test_aeb_nominal), every limit at once."""
    seed, limits = args
    p, lm = VehicleParams(), LongitudinalMap()
    sim, st, src = LiteSim(p, lm), AutonomyStack(p, lm, MPCConfig(), ReferenceConfig()), ExpertPolicy()
    cfgs = {m: replace(AebConfig(), arc_rad=m) for m in limits if m != "route"}
    rng = np.random.default_rng(seed)
    obs = sim.reset(make_scenario("nominal", seed))
    st.reset(sim.route())
    states = {m: AebState() for m in limits}
    trig, was, action = dict.fromkeys(limits, 0), dict.fromkeys(limits, False), None
    for k in range(4000):
        f = st.features(obs)
        if k % POLICY_PERIOD == 0:
            action = src(f.z, f)
        out = st.act(obs, action, f)
        noisy = [replace(o, x=o.x + rng.normal(0, 0.3), y=o.y + rng.normal(0, 0.3)) for o in obs.objects]
        for m in limits:
            if m == "route":
                objs, d, cfg = objects_from_route(obs.ego, noisy, sim.route(), f.route_s), 0.0, AebConfig()
            else:
                objs, d, cfg = objects_from_ground_truth(obs.ego, noisy, cfgs[m]), out.control.delta, cfgs[m]
            eng, _, states[m] = aeb(objs, obs.ego.vx, f.mu_est, states[m], cfg, d)
            trig[m], was[m] = trig[m] + (eng and not was[m]), eng
        obs, info = sim.step(out.command)
        if info.route_completed or info.collision != "none" or info.timeout or info.blocked:
            break
    return {"seed": seed, "triggers": {str(m): trig[m] for m in limits}}


class AebStack(AutonomyStack):
    """The stack planning blind (no objects), with AEB braking on ground truth over its command: the media runs."""

    def __init__(self, *a, mode, cfg, **k):
        super().__init__(*a, **k)
        self.mode, self.cfg, self.log = mode, cfg, []

    def reset(self, route, lanes=(0, 0)):
        super().reset(route, lanes)
        self.state, self.log = AebState(), []

    def act(self, obs, action, features=None):
        out = super().act(replace(obs, objects=()), action, features)
        if self.mode == "route":
            objs, d = objects_from_route(obs.ego, obs.objects, self.route, out.features.route_s), 0.0
        else:
            objs, d = objects_from_ground_truth(obs.ego, obs.objects, self.cfg), out.control.delta
        eng, b, self.state = aeb(objs, obs.ego.vx, 1.0, self.state, self.cfg, d)
        self.log.append(float(eng))
        return replace(out, command=ActuatorCommand(out.command.steer, 0.0, b)) if eng else out


def media(case: dict, mode, out: Path) -> None:
    from decision_media import save_media

    from hybrid_av.eval.runner import run_episode
    from hybrid_av.rl.expert import ConstantAction

    p, lm = VehicleParams(), LongitudinalMap()
    cfg = replace(AebConfig(), arc_rad=mode) if isinstance(mode, float) else AebConfig()
    route = RouteBuilder.arc(case["R"], case["sign"] * 2.0, case["v"])
    box = ScriptedActor(
        1, ObjectClass.CAR, "static_obstacle",
        {"s": 1.7 + case["gap"] + 2.0, "lateral": 0.0, "length": 4.0, "width": 1.9},
    )  # fmt: skip
    scn = Scenario("aeb_curve", 0, route, None, (), 1.0, (box,), (), (), 60.0, case["v"])
    st = AebStack(p, lm, MPCConfig(), ReferenceConfig(), mode=mode, cfg=cfg)
    res = run_episode(LiteSim(p, lm), scn, st, ConstantAction())
    tr = res.trace
    dist = np.hypot(tr["act1_x"] - tr["x"], tr["act1_y"] - tr["y"])
    hit = int(np.argmax(tr["infraction"] > 0)) if (tr["infraction"] > 0).any() else len(tr["t"]) - 1
    save_media(
        tr, out, hit, res.infractions,
        {
            "speed": (tr["vx"], "m/s"),
            "lateral offset from the route (cross-track)": (tr["cross_track"], "m"),
            "centre distance to the stopped car": (dist, "m"),
            "AEB engaged": (np.array(st.log), "0/1"),
        },
    )  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--media", type=Path, help="only render the media of the worst and a typical case under here"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "results/control/d2_aeb_arc.json")
    ap.add_argument("--traces", type=Path, help="save per-case traces (npz) here")
    a = ap.parse_args()
    if a.media:  # cases chosen from the saved results: worst = highest impact speed, typical = median
        rows = json.loads(a.out.read_text())["cases"]
        rows = sorted((r for r in rows if r["sign"] == 1), key=lambda r: r["route"]["impact"])
        media(rows[-1], "route", a.media / "route_worst")
        media(rows[len(rows) // 2], "route", a.media / "route_typical")
        miss = [r for r in rows if r["0.5"]["missed"]]
        media(max(miss, key=lambda r: r["0.5"]["excess"]), 0.5, a.media / "arc0.5_worst_miss")
        return
    cs, modes = cases(), ["none", "oracle", *LIMITS, "route"]
    with Pool(8) as pool:
        res = pool.map(run_case, [(c, m) for c in cs for m in modes])
        nom = pool.map(nominal, [(s, (*LIMITS, "route")) for s in range(50)])
    rows = []
    for i, c in enumerate(cs):
        got = dict(zip(modes, res[i * len(modes) : (i + 1) * len(modes)]))
        if a.traces:
            a.traces.mkdir(parents=True, exist_ok=True)
            np.savez(a.traces / f"R{int(c['R'])}_s{c['sign']}_v{c['v']:.1f}_k{c['k']}.npz",
                     **{str(m): r["trace"] for m, r in got.items()}, obstacle_s=got["none"]["obstacle"])  # fmt: skip
        rows.append({**c, **classify(got)})
    summary = {}
    for m in (*LIMITS, "route"):
        key = str(m)
        summary[key] = {
            "missed_unavoidable": sum(r[key]["missed"] for r in rows),
            "unavoidable_cases": sum(r["unavoidable"] for r in rows),
            "avoidable_hit": sum(r[key]["hit_avoidable"] for r in rows),
            "false_trigger_seeds": [n["seed"] for n in nom if n["triggers"][key]],
        }
        summary[key]["passes"] = (
            not summary[key]["missed_unavoidable"] and not summary[key]["false_trigger_seeds"]
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"cases": rows, "summary": summary}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
