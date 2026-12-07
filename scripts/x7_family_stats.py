"""Parameter spread and unavoidable share of an X7 scenario family over a seed range (E-2, E-3).

Unavoidable = an oracle that brakes at a_rule = min(8, mu * g) after 0.2 s still hits (K-3), simulated
kinematically (constant-speed ego, straight route). occluded_pedestrian: the oracle reacts at first visibility
(never visible: no reaction). lead_hard_brake: the lead is always visible, so the oracle reacts 0.2 s after the
lead starts braking. Other families have no oracle model here.
"""

import argparse
import sys

import numpy as np

from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.occlusion import visible
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.vehicle.params import VehicleParams

G, DELAY, DT, A_MAX, CAR_LEN = 9.81, 0.2, 0.05, 8.0, 4.5
_P = VehicleParams()
OFF, EGO_L, EGO_W = ego_box_offset(_P), _P.length, _P.width


def _ego_x(v: float, t_react: float | None, a: float, t: np.ndarray) -> np.ndarray:
    """CG position: constant speed, then braking at `a` from t_react + DELAY until standstill."""
    if t_react is None:
        return v * t
    tb = np.clip(t - t_react - DELAY, 0.0, v / a)
    return v * np.minimum(t, t_react + DELAY) + v * tb - 0.5 * a * tb**2


def ped_unavoidable(s, lw: float = 3.5, s_c: float = 100.0) -> bool:
    v, mu = s.ego_start_speed, s.base_mu
    cars, ped = s.actors[:2], s.actors[2]
    p = ped.params
    t = np.arange(0.0, (s_c + 10.0) / max(v, 0.1), DT)
    trig = ped.script[0].when.value
    start = np.argmax((s_c - v * t) / max(v, 0.1) < trig)  # first tick the walk starts
    y = p["side"] * (lw / 2 + 2.0) - p["side"] * np.clip((t - t[start]) * p["speed"], 0.0, lw + 4.0)
    y = np.where(t >= t[start], y, p["side"] * (lw / 2 + 2.0))
    boxes = [(c.params["s"], c.params["lateral"], c.params["length"], c.params["width"], 0.0) for c in cars]
    x0 = v * t  # first visibility is found on the constant-speed run: braking only starts after it
    seen = [visible((x0[k] + OFF, 0.0), (s_c, y[k]), boxes) for k in range(len(t))]
    t_react = float(t[seen.index(True)]) if True in seen else None
    x = _ego_x(v, t_react, min(A_MAX, mu * G), t) + OFF
    u, w = s_c - x, y  # ped centre in the ego box frame
    d = np.hypot(np.maximum(np.abs(u) - EGO_L / 2, 0.0), np.maximum(np.abs(w) - EGO_W / 2, 0.0))
    return bool((d < 0.25).any())


def lead_unavoidable(s) -> bool:
    p, v = s.actors[0].params, s.ego_start_speed
    t = np.arange(0.0, p["brake_t"] + 2 * v / p["brake_decel"] + 5.0, DT)
    tl = np.clip(t - p["brake_t"], 0.0, v / p["brake_decel"])
    lead = p["s0"] + v * np.minimum(t, p["brake_t"]) + v * tl - 0.5 * p["brake_decel"] * tl**2
    x = _ego_x(v, p["brake_t"], min(A_MAX, s.base_mu * G), t) + OFF
    return bool((lead - CAR_LEN / 2 - (x + EGO_L / 2) <= 0).any())


ORACLES = {"occluded_pedestrian": ped_unavoidable, "lead_hard_brake": lead_unavoidable}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 1000), metavar=("LO", "HI"))
    a = ap.parse_args()
    scns = [make_scenario(a.family, s) for s in range(*a.seeds)]
    cols: dict[str, list[float]] = {"ego_start_speed": [s.ego_start_speed for s in scns],
                                    "base_roughness": [s.base_roughness for s in scns]}  # fmt: skip
    for s in scns:
        for act in s.actors[:3]:  # a few actors are enough to show the drawn spread
            for k, v in act.params.items():
                cols.setdefault(f"actor{act.id}.{k}", []).append(v)
        for e in s.faults:
            cols.setdefault("fault.t_start", []).append(e.t_start)
            cols.setdefault("fault.duration", []).append(e.duration)
    print(f"{a.family}: {len(scns)} seeds {a.seeds[0]}..{a.seeds[1] - 1}")
    for k, v in cols.items():
        if len(v) == len(scns):
            print(f"  {k:28s} min {min(v):9.3f}  mean {np.mean(v):9.3f}  max {max(v):9.3f}")
    if a.family not in ORACLES:
        print("unavoidable share: no oracle model for this family")
        return 0
    share = float(np.mean([ORACLES[a.family](s) for s in scns]))
    print(f"unavoidable share {share:.3f} (acceptance <= 0.10)")
    return int(share > 0.10)


if __name__ == "__main__":
    sys.exit(main())
