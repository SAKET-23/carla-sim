"""C3 open-loop steering step test (pod only, needs CARLA): holds 8 m/s with a throttle P-loop, then applies normalized
steer steps 0 -> +0.1 -> 0 -> -0.1 (2 s each) at 20 Hz. Saves t, steer cmd, measured wheel angle, yaw rate, vy, vx to an npz
and prints the command-to-wheel delay (ticks) and the yaw-rate derivative sign changes after each step.
  python scripts/steer_step_test.py --out runs/steer_step.npz --port 2000 [--dry-run]"""

import argparse
from pathlib import Path

import numpy as np
import yaml

V0, STEPS, STEP_S = 8.0, (0.0, 0.1, 0.0, -0.1), 2.0
ROUTES = Path(__file__).resolve().parents[1] / "configs/scenarios/carla_routes.yaml"


def straight_route() -> dict:
    """First nominal_highway route (Town04_Opt, picked on a pod as a highway run): the test drives only its first ~76 m
    (1.5 s hold + 4 steps of 2 s at 8 m/s), straight on the highway, and never reaches its end."""
    e = yaml.safe_load(ROUTES.read_text())["nominal_highway"][0]
    return {k: e[k] for k in ("town", "start", "goal")}


def sign_changes(r: np.ndarray, eps: float = 1e-3) -> int:
    """Sign flips of dr/dt, ignoring |dr| < eps rad/s (sensor noise)."""
    d = np.diff(r)
    s = np.sign(d[np.abs(d) > eps])
    return int((s[1:] != s[:-1]).sum())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/steer_step.npz"))
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no CARLA)")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(
            f"plan: hold {V0} m/s (P-loop), steer steps {STEPS} for {STEP_S} s each at 20 Hz, port {a.port}"
        )
        rc = straight_route()
        print(f"      route: {rc['town']} {rc['start']} -> {rc['goal']}; output {a.out}")
        return
    from hybrid_av.sim.carla_backend.client import CarlaSimConfig
    from hybrid_av.sim.carla_backend.routes import plain_scenario
    from hybrid_av.sim.carla_backend.sim import CarlaSim
    from hybrid_av.types import ActuatorCommand

    rc = straight_route()
    sim = CarlaSim(CarlaSimConfig(town=rc["town"], port=a.port, sensors=None, no_rendering=True))
    try:
        obs = sim.reset(plain_scenario(rc, V0))
        n_hold, n_step = round(1.5 / sim.dt), round(STEP_S / sim.dt)
        rows = []
        cmds = [0.0] * n_hold + [s for s in STEPS for _ in range(n_step)]
        for k, steer in enumerate(cmds):
            e = obs.ego
            rows.append((e.t, steer, sim.measured_delta(), e.r, e.vy, e.vx))
            thr = float(np.clip(0.3 + 0.1 * (V0 - e.vx), 0.0, 1.0))
            brk = float(np.clip(0.1 * (e.vx - V0), 0.0, 1.0))
            obs, info = sim.step(ActuatorCommand(steer, thr, brk))
            if info.route_completed:
                break
    finally:
        sim.close()
    d = np.array(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, t=d[:, 0], steer=d[:, 1], delta_meas=d[:, 2], r=d[:, 3], vy=d[:, 4], vx=d[:, 5])
    for j in range(1, len(STEPS)):
        k0 = n_hold + j * n_step
        seg = slice(k0, k0 + n_step)
        base = d[k0 - 1, 2]
        moved = np.nonzero(np.abs(d[seg, 2] - base) > 1e-3)[0]
        delay = int(moved[0]) if len(moved) else None
        print(f"step to steer={STEPS[j]:+.1f}: wheel-angle delay {delay} ticks ({(delay or 0) * sim.dt:.2f} s), "
              f"yaw-rate dr/dt sign changes {sign_changes(d[seg, 3])}")  # fmt: skip
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
