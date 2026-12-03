import math

import numpy as np
import pytest

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.actors import ActorManager
from hybrid_av.sim.litesim.idm import IdmParams, idm_accel, idm_step
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.types import EgoState, ObjectClass
from hybrid_av.vehicle.params import VehicleParams

P = IdmParams()
DT = 0.05
R = RouteBuilder.straight(2000, 13.89)


def test_idm_free_road_accel_at_rest():
    assert idm_accel(0.0, None, None, P) == P.a


def test_idm_free_road_converges_to_v0():
    s, v = 0.0, 0.0
    for _ in range(int(120 / DT)):
        s, v = idm_step(s, v, None, None, DT, P)
        assert v <= P.v0
    assert abs(v - P.v0) < 0.05


def _follow(v_lead_of, gap, v, t_end, p=P):
    """Follower behind a leader whose speed is v_lead_of(t); returns (gap, v, a, min_gap)."""
    sl, sf, g_min, a = gap, 0.0, gap, 0.0
    for k in range(int(t_end / DT)):
        vl, g = v_lead_of(k * DT), sl - sf
        a = idm_accel(v, vl, g, p)
        sf, v = idm_step(sf, v, g, vl, DT, p)
        sl += vl * DT
        g_min = min(g_min, sl - sf)
    return sl - sf, v, a, g_min


def test_idm_equilibrium_gap():
    g, v, a, _ = _follow(lambda t: 10.0, 30.0, 10.0, 300)
    want = (P.s_min + v * P.T) / math.sqrt(1 - (v / P.v0) ** P.delta)
    assert abs(g - want) / want < 0.02 and abs(a) < 1e-3


def test_idm_standing_queue_stops_at_s_min():
    g, v, _, g_min = _follow(lambda t: 0.0, 20.0, 10.0, 120)
    assert P.s_min - 0.2 <= g <= P.s_min + 0.5 and g_min > 0 and v < 0.05


def test_idm_hard_braking_leader_no_collision():
    _, _, _, g_min = _follow(lambda t: max(15.0 - 6.0 * max(t - 5.0, 0.0), 0.0), 40.0, 15.0, 40)
    assert g_min > 0


def test_idm_zero_gap_finite():
    a = idm_accel(10.0, 5.0, 0.0, P)
    assert a == P.a_floor and np.isfinite(a)
    assert idm_accel(10.0, 5.0, -1.0, P) == P.a_floor


def _mgr(actors, lanes=(1, 0), seed=0):
    sc = Scenario("t", seed, R, None, (), 1.0, actors, (), (), 600, 10, lanes=lanes)
    return ActorManager(sc, R, np.random.default_rng(seed))


def _idm(id_, s0, lane, v0=13.0):
    return ScriptedActor(
        id_, ObjectClass.CAR, "idm_vehicle", {"s0": s0, "lane": lane, "v0": v0, "length": 4.5}
    )


def _lead(id_, s0, v):
    return ScriptedActor(
        id_,
        ObjectClass.CAR,
        "lead",
        {"s0": s0, "v_cruise": v, "brake_t": 1.0, "brake_to": 0.0, "brake_decel": 4.0},
    )


def _run(m, n):
    ego = EgoState(0, -500.0, 0, 0, 0, 0, 0)
    out = []
    for k in range(n):
        out.append(m.step(k * DT, DT, ego, ego.x))
    return out


def test_idm_vehicle_follows_lead_in_own_lane_only():
    # same s0 and speed: lane 0 car sits behind the braking lead, lane +1 car is free
    m = _mgr((_lead(1, 60.0, 10.0), _idm(2, 20.0, 0, 10.0), _idm(3, 20.0, 1, 10.0)))
    objs = _run(m, int(30 / DT))
    v0_, v1_ = (math.hypot(objs[-1][i].vx, objs[-1][i].vy) for i in (1, 2))
    assert v0_ < 1.0 and v1_ > 8.0
    assert objs[-1][1].x < objs[-1][0].x - 4.5  # no overlap with the stopped lead


def test_idm_ego_as_leader_slows_follower():
    m = _mgr((_idm(2, 0.0, 0, 13.0),), lanes=(0, 0))
    out = None
    for k in range(int(60 / DT)):
        ex = 60.0 + 3.0 * k * DT
        out = m.step(k * DT, DT, EgoState(k * DT, ex, 0.0, 0, 3.0, 0, 0), ex)
    assert abs(math.hypot(out[0].vx, out[0].vy) - 3.0) < 0.5


def test_idm_traffic_seed_determinism():
    acts = (_lead(1, 80.0, 8.0), _idm(2, 0.0, 0), _idm(3, 20.0, 1), _idm(4, 40.0, 0))

    def run(seed):
        return [tuple((o.x, o.y, o.vx) for o in objs) for objs in _run(_mgr(acts, seed=seed), 200)]

    assert run(0) == run(0) and run(0) != run(1)


def test_idm_initial_speed_in_band():
    m = _mgr((_idm(2, 0.0, 0, 13.0),))
    v = math.hypot(m.step(0.0, 0.0, EgoState(0, -500, 0, 0, 0, 0, 0), -500.0)[0].vx, 0)
    assert 0.9 * 13.0 <= v <= 13.0


def _past_end(s0):
    r = RouteBuilder.straight(100, 13.89)
    sc = Scenario(
        "t", 0, r, None, (), 1.0, (_idm(2, s0, 1), _idm(3, s0 - 8.0, 1)), (), (), 600, 10, lanes=(1, 0)
    )
    m = ActorManager(sc, r, np.random.default_rng(0))
    return m.step(0.0, 0.0, EgoState(0, -500.0, 0, 0, 0, 0, 0), -500.0), r


def test_idm_car_past_route_end_continues_straight():
    (a, _), r = _past_end(110.0)
    assert a.x > r.length + 5 and a.y == pytest.approx(3.5)


def test_idm_cars_past_route_end_do_not_overlap():
    (a, b), _ = _past_end(120.0)
    assert a.x - b.x == pytest.approx(8.0) and a.x - b.x > 4.5


def test_idm_ego_leader_uses_box_centre():
    # follower at rest 10 m behind the ego reference point; the gap is to the ego box centre
    p = VehicleParams()
    m = _mgr((_idm(2, 40.0, 0, 13.0),), lanes=(0, 0))
    m._idm[2][1] = 0.0
    out = m.step(0.0, DT, EgoState(0, 50.0, 0, 0, 0, 0, 0), 50.0)[0]
    gap = 50.0 + ego_box_offset(p) - 40.0 - (p.length + 4.5) / 2
    assert out.vx == pytest.approx(idm_step(40.0, 0.0, gap, 0.0, DT, IdmParams(v0=13.0))[1])
