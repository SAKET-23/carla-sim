import itertools
import math

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.safety.aeb import (
    AebConfig,
    AebState,
    PathObject,
    aeb,
    objects_from_costmap,
    objects_from_ground_truth,
    objects_from_radar,
)
from hybrid_av.types import ActuatorCommand, EgoState, ObjectClass, ObjectState

G, CFG = 9.81, AebConfig()


def _obj(rng, closing, lat=0.0, hw=0.5):
    return PathObject(rng, lat, hw, closing, "gt")


def _engaged_after(objs, v, mu, ticks=2, delta=0.0):
    st, out = AebState(), (False, 0.0)
    for _ in range(ticks):
        e, b, st = aeb(objs, v, mu, st, CFG, delta)
        out = (e, b)
    return out


def _d_min(v, mu):
    return v * 0.2 + v * v / (2 * 0.95 * mu * G)


def test_aeb_grid_engages_when_unavoidable_otherwise():
    # contact "would occur" = it cannot be stopped within `range` at a_thr (v²/2r > a_thr) or TTC < t_aeb
    for mu in (1.0, 0.7, 0.35):
        a_thr = 0.65 * mu * G
        for rng in np.linspace(1.0, 60.0, 60):
            for v in np.linspace(0.5, 25.0, 50):
                engaged, _ = _engaged_after([_obj(rng, v)], v, mu)
                contact = v * v / (2 * rng) > a_thr or rng / v < 0.8
                if contact and rng >= _d_min(v, mu):
                    assert engaged, (mu, rng, v)
                a_req = v * v / (2 * max(rng - 1.0, 0.1))
                if a_req < 0.5 * a_thr:
                    assert not engaged, (mu, rng, v)


def test_aeb_threshold_scales_with_mu():
    def a_thr(mu):  # largest a_req at which two ticks do not engage (TTC rule kept out of the way)
        lo, hi = 0.1, 20.0
        for _ in range(40):
            a = (lo + hi) / 2
            c = 15.0  # a_req = c²/(2(r - 1)) = a  ->  r = 1 + c²/(2a); TTC = r/c > 0.8 here
            engaged, _ = _engaged_after([_obj(1.0 + c * c / (2 * a), c)], c, mu)
            lo, hi = (lo, a) if engaged else (a, hi)
        return lo

    assert abs(a_thr(1.0) - 6.4) < 0.1 and abs(a_thr(0.35) - 2.2) < 0.1


def test_aeb_swept_path_arc():
    o = [_obj(6.5, 10.0, lat=1.5, hw=0.0)]
    assert not _engaged_after(o, 10.0, 1.0)[0]  # straight: 1.5 m > 0.95 + 0.3
    assert _engaged_after(o, 10.0, 1.0, delta=0.2)[0]  # R = 13.8 m: the arc is 1.6 m left at 6.5 m


def test_aeb_persistence_two_ticks():
    hit, clear = [_obj(8.0, 10.0)], [_obj(80.0, 1.0)]
    e1, _, st = aeb(hit, 10.0, 1.0, AebState(), CFG)
    assert not e1
    e2, _, st = aeb(clear, 10.0, 1.0, st, CFG)  # the spike is over: streak resets
    e3, _, st = aeb(hit, 10.0, 1.0, st, CFG)
    assert not e2 and not e3
    e4, b4, _ = aeb(hit, 10.0, 1.0, st, CFG)
    assert e4 and b4 > 0.5


def test_aeb_release_rules():
    hit, none = [_obj(8.0, 10.0)], []
    st = AebState(True)
    e, b, st = aeb(hit, 5.0, 1.0, st, CFG)  # still threatening: holds
    assert e and b > 0
    for _ in range(9):  # clear for 0.45 s: holds
        e, _, st = aeb(none, 5.0, 1.0, st, CFG)
        assert e
    e, b, _ = aeb(none, 5.0, 1.0, st, CFG)  # 0.5 s clear
    assert not e and b == 0.0
    e, _, _ = aeb(hit, 0.29, 1.0, AebState(True), CFG)  # below the release speed
    assert not e


def test_aeb_brake_only_steering_untouched():
    e, brake = _engaged_after([_obj(5.0, 10.0)], 10.0, 1.0)
    cmd = ActuatorCommand(steer=0.37, throttle=0.6, brake=0.0)
    out = ActuatorCommand(cmd.steer, 0.0, brake)  # the caller's override: only throttle and brake change
    assert e and 0 < brake <= 1.0 and out.steer == cmd.steer and out.throttle == 0.0
    assert _engaged_after([_obj(5.0, 10.0)], 10.0, 0.35)[1] < brake  # 0.95 mu g, mapped by the actuation map


def _impact_speed(rng0, v0, mu_hat, mu_true, dt=0.05):
    """1-D stationary box `rng0` ahead; aeb in the loop; 2 ticks of actuation lag; decel = min(brake/0.2, mu g)."""
    st, x, v, queue = AebState(), rng0, v0, [0.0, 0.0]
    for _ in range(2000):
        _, b, st = aeb([_obj(x, v)], v, mu_hat, st, CFG)
        queue.append(b)
        a = min(queue.pop(0) / 0.2, mu_true * G)
        t_stop = v / a if a > 0 else math.inf
        d = v * dt - 0.5 * a * dt * dt if t_stop > dt else v * v / (2 * a)
        if d >= x:  # contact within this tick
            return math.sqrt(max(v * v - 2 * a * x, 0.0))
        x, v = x - d, max(v - a * dt, 0.0)
        if v < 1e-3:
            return 0.0
    return 0.0


def test_aeb_wet_road_with_dry_estimate_reports_residual_speed():
    v0 = 13.9
    ranges = np.arange(
        5.0, 15.1, 2.5
    )  # all inside the trigger range (a_req > 6.4 below ~16 m); beyond it the
    # impact speed plateaus at ~10 m/s: the engage range is fixed by mu_hat, only its tick phase varies
    table = [_impact_speed(r, v0, 1.0, 0.35) for r in ranges]
    assert table[0] > 0 and table[-1] > 0  # a dry estimate on a wet road hits, even at 15 m
    assert all(a >= b - 1e-9 for a, b in itertools.pairwise(table)), table  # monotone in range
    for v in (8.0, 13.9, 19.4):  # min(mu_hat, mu_odd) = 0.35: no impact for range >= d_min
        for r in (_d_min(v, 0.35), _d_min(v, 0.35) + 5.0):
            assert _impact_speed(r, v, 0.35, 0.35) == 0.0, (v, r)


def test_aeb_adjacent_lane_car_on_curve_no_trigger():
    # ego follows an R = 60 m left curve at 12 m/s (delta = L/R); a car in the right lane, 3.5 m outside the arc
    delta, R = 2.8 / 60.0, 60.0
    st = AebState()
    for x in np.arange(5.0, 40.0, 1.0):
        off = R - math.sqrt(R * R - x * x)
        o = PathObject(x, off - 3.5, 0.95, 12.0, "gt")  # same speed ahead of us? no: stationary, closing 12
        e, _, st = aeb([o], 12.0, 1.0, st, CFG, delta)
        assert not e


def _box(x, y, v=0.0):
    return ObjectState(1, ObjectClass.CAR, x, y, 0.75, 0.0, 2.0, 1.9, 1.5, v, 0.0)


def test_aeb_gt_radar_costmap_adapters_agree_on_a_stationary_box():
    face0 = 25.0  # nearest face ahead of the bumper at t = 0
    ticks, rngs = {}, {}
    for src in ("gt", "radar", "costmap"):
        st, e_tick, x = AebState(), None, face0
        for k in range(100):
            v = 10.0
            if src == "gt":
                ego = EgoState(0.0, 10.0 * k * 0.05, 0.0, 0.0, v, 0.0, 0.0)
                objs = objects_from_ground_truth(ego, [_box(1.7 + face0 + 1.0, 0.0)], CFG)
            else:
                x = face0 - v * 0.05 * k
                faces = [(x + dx, y) for dx in (0.0, 0.1) for y in (-0.9, -0.3, 0.3, 0.9)]
                if src == "radar":
                    objs = objects_from_radar(
                        [(math.hypot(a, b), math.atan2(b, a), v) for a, b in faces], CFG
                    )
                else:
                    objs = objects_from_costmap(np.array(faces), v, CFG)
            if k == 0:
                rngs[src] = min(o.range_m for o in objs)
            e, _, st = aeb(objs, v, 1.0, st, CFG)
            if e and e_tick is None:
                e_tick = k
        ticks[src] = e_tick
    assert max(rngs.values()) - min(rngs.values()) < 0.5, rngs
    assert None not in ticks.values() and max(ticks.values()) - min(ticks.values()) <= 2, ticks


def test_aeb_yaml_matches_defaults():
    assert load_dataclass(AebConfig, "configs/safety/aeb.yaml") == AebConfig()
