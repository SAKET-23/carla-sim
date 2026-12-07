"""At-fault collision rule (K-3): would braking at a_rule after a 0.2 s delay from first visibility have avoided contact?"""

import numpy as np

from hybrid_av.geometry import obb_overlap
from hybrid_av.safety.aeb import AebConfig, aeb_decel
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

G = 9.81
_P = VehicleParams()
_LM = LongitudinalMap()
_DEFAULT_BOX = (_P.length, _P.width, ego_box_offset(_P))
_COLLISION_CODES = (1, 2, 3)  # eval.runner.INFRACTION_KEYS: collision_pedestrian, _vehicle, _static


def _box(trace: dict, i: int, k: int, dt: float) -> tuple[float, float, float, float, float]:
    """Actor box at row k; one row past the log it is extrapolated at its last velocity."""
    j, extra = min(k, len(trace["t"]) - 1), max(k - len(trace["t"]) + 1, 0) * dt
    g = lambda f: float(trace[f"act{i}_{f}"][j])
    return g("x") + extra * g("vx"), g("y") + extra * g("vy"), g("yaw"), g("length"), g("width")


def at_fault(trace: dict, actor_id: int, delay_s: float = 0.2, lm: LongitudinalMap = _LM) -> bool:
    """True if the ego struck `actor_id` and the oracle brake would have avoided it. a_rule = aeb_decel = min(a_max,
    0.95 mu g, the plant's full-brake decel (5 m/s2 for the default map)): the oracle never judges with braking the vehicle cannot produce.

    Struck = a collision infraction row and `actor_id`'s box overlaps the ego box at the contact pose
    (shortcut: the infraction class is not matched to the actor class). An actor in
    `trace["right_of_way_ids"]` struck by a moving ego is always at fault. The replay drives the ego straight
    along its heading at first visibility (shortcut: ignores steering, upgrade if curved cases matter).
    """
    rows = np.flatnonzero(np.isin(trace["infraction"], _COLLISION_CODES))
    if rows.size == 0:
        return False
    ic = int(rows[0])
    ids = sorted(int(k[3:-2]) for k in trace if k.startswith("act") and k.endswith("_x"))
    dt = float(trace["t"][1] - trace["t"][0])
    length, width, off = trace.get("ego_box", _DEFAULT_BOX)
    if "final_pose" in trace:  # the runner's post-step contact pose
        _, cx, cy, cpsi = trace["final_pose"]
    else:  # row ic is pre-step: contact is one step later
        cpsi = float(trace["psi"][ic])
        cx, cy = (
            trace["x"][ic] + trace["vx"][ic] * dt * np.cos(cpsi),
            trace["y"][ic] + trace["vx"][ic] * dt * np.sin(cpsi),
        )
    ego_c = (cx + off * np.cos(cpsi), cy + off * np.sin(cpsi), cpsi, length, width)
    hit = [i for i in ids if not np.isnan(b := _box(trace, i, ic + 1, dt))[0] and obb_overlap(ego_c, b)]
    if actor_id not in hit:
        return False
    if actor_id in trace.get("right_of_way_ids", ()) or actor_id in trace.get(
        "occluder_ids", ()
    ):  # parked: never hidden
        return bool(trace["vx"][ic] > 0.1)
    fv = dict(zip(trace["fv_ids"], trace["fv_t"], strict=True)).get(actor_id, np.nan)
    if np.isnan(fv):
        return False  # never visible: unavoidable
    iv = int(np.searchsorted(trace["t"], fv - 1e-9))
    a = aeb_decel(float(trace["mu_true"][iv]), AebConfig(), lm)  # what the plant can deliver, as AEB plans
    v0, (x0, y0, psi) = float(trace["vx"][iv]), (trace["x"][iv], trace["y"][iv], trace["psi"][iv])
    for k in range(iv, ic + 2):  # row ic is pre-step: contact happens at ic + 1, where the logs end
        tau = (k - iv) * dt
        tb = min(max(tau - delay_s, 0.0), v0 / a)  # braking time, capped at standstill
        d = v0 * min(tau, delay_s) + v0 * tb - 0.5 * a * tb**2 + off
        ego = (x0 + d * np.cos(psi), y0 + d * np.sin(psi), psi, length, width)
        box = _box(trace, actor_id, k, dt)
        if not np.isnan(box[0]) and obb_overlap(ego, box):
            return False
    return True
