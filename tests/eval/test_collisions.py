import numpy as np
import pytest

from hybrid_av.eval.collisions import at_fault
from hybrid_av.eval.criticality import min_ttc, pet, rss_longitudinal
from hybrid_av.eval.runner import INFRACTION_KEYS

DT = 0.05


def _actor(n, x, y, vx=0.0, vy=0.0, length=0.5, width=0.5, i=1):
    full = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
    fields = {"x": x, "y": y, "yaw": 0.0, "vx": vx, "vy": vy, "length": length, "width": width}
    return {f"act{i}_{k}": full(v) for k, v in fields.items()}


def _trace(v, ped_x, n, mu=1.0, fv=0.0, code=1, row=()):
    """Ego drives +x at v from x=0 (box 4 x 2 m, centred on the CG); one pedestrian at (ped_x, 0)."""
    t = np.arange(n) * DT
    infraction = np.zeros(n, np.int8)
    infraction[-1] = code
    tr = {
        "t": t, "x": v * t, "y": np.zeros(n), "psi": np.zeros(n), "vx": np.full(n, float(v)), "vy": np.zeros(n),
        "mu_true": np.full(n, mu), "infraction": infraction, "ego_box": np.array([4.0, 2.0, 0.0]),
        "fv_ids": np.array([1]), "fv_t": np.array([fv]), "right_of_way_ids": np.array(row, int),
        **_actor(n, ped_x, 0.0),
    }  # fmt: skip
    return tr


def test_at_fault_picks_the_actor_overlapping_at_contact():
    # parked car (box x 30..34.5, y 1.3..3.3) is nearer the ego CG at contact than the pedestrian that the
    # ego's left front corner clips at (35, 1.0)
    n = 131
    tr = _trace(5.0, 35.0, n, code=1)
    tr |= _actor(n, 32.25, 2.3, length=4.5, width=2.0, i=2)
    tr["act1_y"][:] = 1.0
    tr["fv_ids"], tr["fv_t"] = np.array([1, 2]), np.array([0.0, 0.0])
    assert at_fault(tr, 1) is True and at_fault(tr, 2) is False


def test_collision_codes_match_runner():
    assert INFRACTION_KEYS[:3] == ("collision_pedestrian", "collision_vehicle", "collision_static")


def test_at_fault_oracle_avoidable():  # ego 14 m/s, pedestrian first visible at 25 m, no braking
    # front at x+2, ped back edge at 27.25-0.25 = 27 -> gap 25; contact when x = 25
    tr = _trace(14.0, 27.25, int(25 / 14 / DT) + 1)
    assert at_fault(tr, 1) is True  # braking from visibility stops at 15.05 m < 25 m


def test_at_fault_unavoidable_at_low_mu():  # mu 0.3 (a_rule 2.94), visible at 10 m
    tr = _trace(14.0, 12.25, int(10 / 14 / DT) + 1, mu=0.3)
    assert at_fault(tr, 1) is False


def test_at_fault_never_visible_is_unavoidable():
    tr = _trace(14.0, 27.25, int(25 / 14 / DT) + 1)
    tr["fv_t"] = np.array([np.nan])
    assert at_fault(tr, 1) is False


def test_at_fault_right_of_way_struck():
    assert at_fault(_trace(5.0, 7.25, 30, fv=np.nan, row=[1]), 1) is True
    stopped = _trace(0.0, 2.2, 30, fv=np.nan, row=[1])  # ego stationary: not at fault
    assert at_fault(stopped, 1) is False


def test_at_fault_requires_contact():
    assert at_fault(_trace(14.0, 27.25, 20, code=0), 1) is False


def test_min_ttc_and_pet_hand_cases():
    n = 100
    t = np.arange(n) * DT
    tr = {
        "t": t,
        "x": 10.0 * t,
        "y": np.zeros(n),
        "psi": np.zeros(n),
        "vx": np.full(n, 10.0),
        "vy": np.zeros(n),
    }
    tr |= _actor(n, 100.0 - 5.0 * t, 0.0, vx=-5.0)  # closing at 15 m/s
    gap_last = 100.0 - 15.0 * t[-1]
    assert min_ttc(tr) == pytest.approx(gap_last / 15.0)
    # ego reaches (50, 0) at t = 5; the actor crosses along y and is there at t = 7
    cross = _actor(n * 2, 50.0, -2.0 * (7.0 - np.arange(n * 2) * DT), vy=2.0)
    t2 = np.arange(n * 2) * DT
    tr2 = {"t": t2, "x": 10.0 * t2, "y": np.zeros(n * 2), "psi": np.zeros(n * 2), "vx": np.full(n * 2, 10.0), "vy": np.zeros(n * 2)}  # fmt: skip
    assert pet(tr2 | cross, (50.0, 0.0)) == pytest.approx(2.0)


def test_rss_longitudinal_textbook():
    p = {"rho": 0.5, "a_max_accel": 3.0, "b_min": 4.0, "b_max": 8.0}
    d_min = 20 * 0.5 + 0.5 * 3 * 0.5**2 + (20 + 0.5 * 3) ** 2 / (2 * 4) - 20**2 / (2 * 8)  # 43.15625
    assert rss_longitudinal(20.0, 20.0, 50.0, p) == pytest.approx(50.0 - d_min)  # margin: gap - d_min


def test_at_fault_striking_a_parked_actor():  # occluders have no first_visible_t but are never hidden
    tr = _trace(5.0, 7.25, 30, fv=np.nan, code=3)
    tr["occluder_ids"] = np.array([1])
    assert at_fault(tr, 1) is True
    tr["vx"][:] = 0.0  # ego already stationary
    assert at_fault(tr, 1) is False


def test_at_fault_oracle_uses_plant_full_brake():
    # ego brakes at the plant's 5 m/s2 from 10 m/s (0.2 s delay) and still hits a pedestrian crossing at 11.75 m
    # (contact at 1.2 s). Braking at 8 m/s2 would have stopped at 8.25 m, but the vehicle cannot produce it.
    tr = _trace(10.0, 11.75, 25)
    tau = np.maximum(tr["t"] - 0.2, 0.0)
    tr["x"] = 10.0 * np.minimum(tr["t"], 0.2) + 10.0 * tau - 2.5 * tau**2
    tr["vx"] = 10.0 - 5.0 * tau
    tr["act1_y"] = -4.0 + 3.0 * tr["t"]
    assert at_fault(tr, 1) is False
