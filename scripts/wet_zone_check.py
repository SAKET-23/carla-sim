"""Pod check for the wet-zone friction box (Plan fix-plan F1): needs a CARLA server; `--dry-run` only prints the plan.

Drives straight at 13 m/s into a `static.trigger.friction` box, logs the speed per tick across the entry, then brakes
fully inside the box. Pass: no speed drop > 1 m/s per tick at entry, and measured deceleration / g = target mu +- 0.03.
"""

import argparse
import statistics
import sys
from pathlib import Path

import yaml

from hybrid_av.sim.base import FrictionZone
from hybrid_av.types import ActuatorCommand

G = 9.81
ROOT = Path(__file__).resolve().parent.parent
CURVE = "-11.97,-204.81,0.0,-178.6:-84.97,-151.12,0.0"  # Town03_Opt: 38 m straight, then the arc (see calibrate_friction)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no CARLA)")
    ap.add_argument("--speed", type=float, default=13.0)
    ap.add_argument("--zone", type=float, nargs=2, default=(10.0, 38.0), metavar=("S_START", "S_END"))
    ap.add_argument("--target-mu", type=float, default=0.35)
    ap.add_argument("--scale", type=float, help="tire_friction_scale (default: wet_curve.yaml)")
    ap.add_argument("--town", default="Town03_Opt")
    a = ap.parse_args(argv)
    scale = (
        a.scale
        or yaml.safe_load((ROOT / "configs/scenarios/wet_curve.yaml").read_text())[
            "carla_tire_friction_scale"
        ]
    )
    print(
        f"plan: {a.town}, straight at {a.speed} m/s into a friction box s={a.zone[0]}..{a.zone[1]} m "
        f"(box friction = base x {scale}); log speed per tick across the entry; full brake once 5 ticks inside; "
        f"pass: max per-tick speed drop at entry < 1 m/s and decel/g = {a.target_mu} +- 0.03"
    )
    if a.dry_run:
        return 0

    from calibrate_friction import parse_curve  # same folder: scripts/ is on sys.path

    from hybrid_av.sim.carla_backend.client import CarlaSimConfig
    from hybrid_av.sim.carla_backend.routes import plain_scenario
    from hybrid_av.sim.carla_backend.sim import CarlaSim

    sim = CarlaSim(CarlaSimConfig(town=a.town, sensors=None, no_rendering=True, tire_friction_scale=scale))
    try:
        obs = sim.reset(
            plain_scenario(parse_curve(CURVE, a.town), a.speed, (FrictionZone(*a.zone, a.target_mu),))
        )
        log, inside = [], 0
        while len(log) < 1200 and not (
            log and log[-1][4] and obs.ego.vx < 1.0
        ):  # accelerate from rest, stop once braked to rest
            wet = obs.friction_true < 1.0
            inside = inside + 1 if wet else 0
            brake = inside >= 5
            obs, info = sim.step(
                ActuatorCommand(
                    0.0,
                    0.0 if brake else min(1.0, max(0.0, 0.3 + 0.1 * (a.speed - obs.ego.vx))),
                    1.0 if brake else 0.0,
                )
            )
            log.append((len(log), info.route_s, obs.ego.vx, obs.friction_true, brake))
            print(
                f"tick {log[-1][0]:4d} s={log[-1][1]:7.2f} vx={log[-1][2]:6.2f} mu_true={log[-1][3]:.2f} brake={int(brake)}"
            )
            if info.collision != "none" or info.off_road or info.route_s > a.zone[1]:
                break
    finally:
        sim.close()
    entry = [i for i, r in enumerate(log) if r[3] < 1.0]
    drop = max((log[i - 1][2] - log[i][2] for i in range(1, len(log)) if not log[i][4]), default=0.0)
    braking = [
        (log[i][2], (log[i - 1][2] - log[i][2]) / sim.dt)
        for i in range(1, len(log))
        if log[i - 1][4] and log[i][2] > 3.0
    ]
    decel_g = statistics.median(d for _, d in braking) / G if braking else float("nan")
    ok = bool(entry) and drop < 1.0 and abs(decel_g - a.target_mu) <= 0.03
    print(
        f"entry tick {entry[0] if entry else None}; max per-tick speed drop before braking {drop:.2f} m/s; decel/g {decel_g:.3f}"
    )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
