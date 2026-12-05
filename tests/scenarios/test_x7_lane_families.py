import numpy as np
import pytest
import yaml

from hybrid_av.scenarios import dump_concrete, make_scenario
from hybrid_av.scenarios.pass_rules import PASS_RULES

from .test_x7_families import _CFG, _STOP, _actor, _drawn, _lead_trace, _trace

FAMILIES = ["cut_in", "highway_merge", "construction_bypass", "stopped_vehicle"]
_EGO_CUTTER_HALF = 4.6  # (4.7 + 4.5) / 2, bumper gap to centre distance


def _drawn_lane(f, s, c):
    if f == "cut_in":
        p, trig = s.actors[0].params, s.actors[0].script[0].when
        closing = s.ego_start_speed - p["v"]
        gap = trig.value - _EGO_CUTTER_HALF
        return {
            "gap": gap, "rel_speed": p["v"] - s.ego_start_speed, "ttc": gap / closing,
            "t_cut": (p["s0"] - trig.value) / closing,
        }  # fmt: skip
    if f == "highway_merge":
        idm = [a.params for a in s.actors if a.kind == "idm_vehicle"]
        s0 = sorted(p["s0"] for p in idm)
        return {
            "headway": list(np.diff(s0)), "speed_diff": idm[0]["v0"] - s.ego_start_speed,
            "ramp_end_s": next(a.params["s"] for a in s.actors if a.kind == "static_obstacle"),
        }  # fmt: skip
    return _drawn(f, s, c)


@pytest.mark.parametrize("f", FAMILIES)
def test_lane_family_seed_determinism(f):
    assert dump_concrete(make_scenario(f, 50001)) == dump_concrete(make_scenario(f, 50001))
    assert dump_concrete(make_scenario(f, 50001)) != dump_concrete(make_scenario(f, 50002))


@pytest.mark.parametrize("f", FAMILIES)
def test_lane_family_ranges(f):
    c = yaml.safe_load((_CFG / f"{f}.yaml").read_text())
    seen: dict[str, list[float]] = {}
    for seed in range(1000):
        for k, val in _drawn_lane(f, make_scenario(f, seed), c).items():
            lo, hi = c[k]
            vals = val if isinstance(val, list) else [val]
            assert all(lo - 1e-6 <= x <= hi + 1e-6 for x in vals), (k, val, lo, hi)
            seen.setdefault(k, []).extend(vals)
    for k, vals in seen.items():
        assert min(vals) < max(vals), f"{k} collapsed"


def test_cut_in_ttc_at_cut_in_in_range():
    for seed in range(1000):
        s = make_scenario("cut_in", seed)
        p, trig = s.actors[0].params, s.actors[0].script[0].when
        assert (trig.kind, trig.actor_id, s.actors[0].script[0].action) == ("ego_dist", 1, "cut_in")
        assert p["t_lc"] == 2.0
        ttc = (trig.value - _EGO_CUTTER_HALF) / (s.ego_start_speed - p["v"])
        assert 0.8 - 1e-6 <= ttc <= 3.0 + 1e-6, (seed, ttc)


def test_bypass_variants_enumerated():
    def variant(s):
        k = {a.kind for a in s.actors}
        return "busy" if "idm_vehicle" in k else "oncoming" if "oncoming_stream" in k else "free"

    seen = {variant(make_scenario("construction_bypass", s)) for s in range(1000)}
    assert seen == {"free", "busy", "oncoming"}
    for adj, lanes in (("free", (1, 0)), ("busy", (1, 0)), ("oncoming", (0, 0))):
        assert make_scenario("construction_bypass", 3, {"adjacent_lane": adj}).lanes == lanes
    n = {len(make_scenario("stopped_vehicle", s).actors) for s in range(1000)}
    assert n == {1, 2}  # free, blocked


def _merge_trace(follower_decel=0.0, code=0, stop_x=None):
    n = 200
    tr = _trace(12.0, n, stop_x=stop_x, code=code, block_s=100.0, block_length=1.0, block_width=3.0)
    tr |= _actor(n, 50.0, 3.5, 2, 4.5, 1.9)
    t = tr["t"]
    tr["act2_vx"] = np.maximum(12.0 - follower_decel * np.minimum(t, 2.0), 0.0)
    tr["route_completion"] = 1.0
    return tr


def test_merge_decel_rule_flags_hard_braking_follower():
    assert PASS_RULES["highway_merge"](_merge_trace(2.5)) is True
    assert PASS_RULES["highway_merge"](_merge_trace(3.5)) is False


@pytest.mark.parametrize(
    "f,good,bad",
    [
        ("cut_in", _lead_trace(0), _lead_trace(2)),
        ("highway_merge", _merge_trace(), _merge_trace(code=3, stop_x=95.0)),  # hit the ramp end: not merged
    ],
)
def test_lane_family_pass_rule(f, good, bad):
    assert PASS_RULES[f](good) is True
    assert PASS_RULES[f](bad) is False


def test_construction_bypass_pass_rule_by_adjacent_lane():
    stop = _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 1.5, **_STOP, route_completion=0.4)
    short = _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 0.5, **_STOP, route_completion=0.4)
    passed = _trace(10.0, 200, **_STOP)  # route completed
    rule = PASS_RULES["construction_bypass"]
    for adj in ("busy", "oncoming"):  # stopping >= 1 m before the first cone also passes
        assert rule(stop | {"adjacent_lane": adj}) and not rule(short | {"adjacent_lane": adj})
        assert rule(passed | {"adjacent_lane": adj})
    assert rule(passed | {"adjacent_lane": "free"})
    assert not rule(stop | {"adjacent_lane": "free"})  # free: must pass


def test_merge_traffic_alone_does_not_brake_hard():
    """The 3 m/s2 limit must measure the ego's effect: the IDM stream alone, ego far away, stays under it."""
    from hybrid_av.sim.litesim.actors import ActorManager
    from hybrid_av.types import EgoState

    for seed in range(200):
        scn = make_scenario("highway_merge", seed)
        am = ActorManager(scn, scn.route, np.random.default_rng(0))
        ego, prev, worst = EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0), None, 0.0
        for k in range(400):
            objs = [o for o in am.step(k * 0.05, 0.05, ego, 0.0) if o.id > 1]
            v = np.array([np.hypot(o.vx, o.vy) for o in objs])
            worst = min(worst, float(((v - prev) / 0.05).min())) if prev is not None else worst
            prev = v
        assert worst > -3.0, (seed, worst)
