import dataclasses

import numpy as np
import pytest

from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.prediction.lane_aligned import LanePredConfig, lane_change_features, lane_hypotheses
from hybrid_av.prediction.physics import PhysicsConfig
from hybrid_av.types import ObjectClass, ObjectState, TrackDetail

from .stub_graph import arc, line, stub_graph_from_polylines

CFG = LanePredConfig(
    r0=0.3, r_slope=0.4
)  # the A5 design values for the radius, independent of the fitted defaults


def car(x=0.0, y=0.0, v=10.0, psi=0.0, w=0.0, vlat=0.0):
    """Car with speed v along psi plus lateral velocity vlat (left of psi positive)."""
    vx, vy = v * np.cos(psi) - vlat * np.sin(psi), v * np.sin(psi) + vlat * np.cos(psi)
    obj = ObjectState(1, ObjectClass.CAR, x, y, 0.0, psi, 4.5, 1.8, 1.5, vx, vy, yaw_rate=w)
    P = np.diag([0.03, 0.03, 0.1, 0.5, 0.003, 0.01, 0.1])  # sd 0.17 m: the tracker's lateral sd on boxes
    return TrackDetail(obj, np.array([x, y, 0, v, psi, w, 0.0]), P, np.array([1.0, 0, 0]), 0.9, False, 10.0)


def fork_graph():
    # one road into a junction, three branches: left, straight, right
    return stub_graph_from_polylines(
        [
            line(-50, 0, 0, 0),
            arc(0, 10, 10, -np.pi / 2, 0.0),
            line(0, 0, 80, 0),
            arc(0, -10, 10, np.pi / 2, 0.0),
        ]
    )


def two_lanes(lane_change):
    return stub_graph_from_polylines([line(0, 0, 200, 0), line(0, 3.5, 200, 3.5)], lane_change=lane_change)


def test_follows_curve():
    r = 60.0
    g = stub_graph_from_polylines([line(-30, 0, 0, 0), arc(0, r, r, -np.pi / 2, 0.0)])
    (h,) = lane_hypotheses(car(x=-10.0), g, CFG)
    on = np.hypot(h.x[15:], h.y[15:] - r)  # past x=0 the path stays on the arc
    np.testing.assert_allclose(on[h.x[15:] > 1], r, atol=0.5)
    assert h.psi[-1] > 0.1 and h.y[-1] > 1.0  # the physics rollout would go straight on


def test_junction_branches_probabilities_sum_to_one():
    hs = lane_hypotheses(car(x=-20.0), fork_graph(), CFG)
    assert len(hs) == 3
    assert sum(h.prob for h in hs) == pytest.approx(1.0)
    assert max(h.prob for h in hs) - min(h.prob for h in hs) < 1e-9  # no yaw rate: uniform
    assert {np.sign(round(h.y[-1])) for h in hs} == {-1.0, 0.0, 1.0}


def test_junction_yaw_rate_favours_its_side():
    hs = lane_hypotheses(car(x=-20.0, w=0.4), fork_graph(), CFG)
    assert max(hs, key=lambda h: h.prob).y[-1] > 3.0  # left branch


def test_lane_change_branch_only_if_marking_allows():
    d = car(y=0.9, vlat=1.2)
    assert len(lane_hypotheses(d, two_lanes(False), CFG)) == 1
    hs = lane_hypotheses(d, two_lanes(True), CFG)
    assert len(hs) == 2
    lc = min(hs, key=lambda h: h.prob if h.y[-1] > 2 else 9)
    assert 3.0 < lc.y[-1] <= 3.5 and 0.05 < lc.prob < 1  # still converging at 3 s: the marking delay


def test_lane_change_branch_probability_is_not_a_lane_keep_artifact():
    hs = lane_hypotheses(car(y=0.9, vlat=1.2), two_lanes(True), CFG)
    assert sum(h.prob for h in hs) == pytest.approx(1.0)


def test_off_graph_returns_empty():
    g = stub_graph_from_polylines([line(0, 0, 200, 0)])
    assert lane_hypotheses(car(y=30.0), g, CFG) == []
    assert lane_hypotheses(car(psi=np.pi / 2), g, CFG) == []  # across the lane


def _lc_prob(vlat):
    hs = lane_hypotheses(car(y=0.5, vlat=vlat), two_lanes(True), CFG)
    return max((h.prob for h in hs if h.y[-1] > 2.0), default=0.0)


def test_cut_in_probability_rises_with_lateral_rate():
    ps = [_lc_prob(v) for v in (0.5, 1.0, 1.5)]
    assert ps[0] < ps[1] < ps[2]


def test_lateral_wobble_below_amplitude_stays_under_0p3():
    for amp_phase in np.linspace(0, 2 * np.pi, 13):
        d, rate = 0.2 * np.sin(amp_phase), 0.2 * 2 * np.pi * 0.5 * np.cos(amp_phase)
        hs = lane_hypotheses(car(y=d, vlat=rate), two_lanes(True), CFG)
        assert max((h.prob for h in hs if h.y[-1] > 2.0), default=0.0) < 0.3


def _lc_with(y, vlat, var=0.1):
    d = car(y=y, vlat=vlat)
    P = d.P.copy()
    P[1, 1] = var
    d = dataclasses.replace(d, P=P)
    hs = lane_hypotheses(d, two_lanes(True), LanePredConfig(r0=0.3, r_slope=0.4))
    return max((h.prob for h in hs if h.y[-1] > 2.0), default=0.0)


def test_lateral_variance_lowers_lane_change_probability():
    assert _lc_with(0.8, 0.8, var=2.0) < 0.5 * _lc_with(0.8, 0.8, var=0.01)


def test_offset_without_motion_toward_the_marking_is_not_a_lane_change_feature():
    # 0.9 m toward the marking but drifting back to the centre: a wobble, not a cut-in
    _, offset, u = lane_change_features(1.75, 0.9, -0.5, 1.0)
    assert offset == 0.0 and u == 0.0


def test_stationary_object_gets_no_lane_hypothesis():
    assert lane_hypotheses(car(v=0.0), two_lanes(True), CFG) == []


@pytest.mark.parametrize("graph", ["stub", "synthetic"])
def test_straight_lane_speed_profile(graph):
    if graph == "stub":
        g, d = stub_graph_from_polylines([line(0, 0, 300, 0)]), car(x=5.0)
    else:
        g = LaneGraph.synthetic(2, 2, 1, block_m=200.0)
        s = g.segments[0]
        x, y = s.center[3]
        d = car(x=x, y=y, psi=float(np.arctan2(*(s.center[4] - s.center[3])[::-1])))
    hs = lane_hypotheses(d, g, CFG)
    assert hs and sum(h.prob for h in hs) == pytest.approx(1.0)
    h = hs[0]
    assert len(h.x) == 31 and h.radius[0] == pytest.approx(0.3) and h.radius[-1] > h.radius[0]
    assert np.hypot(h.x[-1] - h.x[0], h.y[-1] - h.y[0]) == pytest.approx(30.0, abs=1.0)


def test_lane_change_probability_can_exceed_one_half():
    cfg = LanePredConfig(w=(float(np.log(4.0)), 0.0, 0.0, 0.0))  # p_lc = 0.8
    hs = lane_hypotheses(car(y=0.9, vlat=1.2), two_lanes(True), cfg)  # lane change reaches the neighbour
    assert max(h.prob for h in hs if h.y[-1] > 2.0) == pytest.approx(0.8)


def test_yaw_rate_gain_is_configurable():
    hs = lane_hypotheses(car(x=-20.0, w=0.4), fork_graph(), LanePredConfig(yaw_gain=0.0))
    assert max(h.prob for h in hs) - min(h.prob for h in hs) < 1e-9


def test_tau_a_comes_from_the_physics_config():
    d = car()
    from dataclasses import replace

    d = replace(d, obj=replace(d.obj, ax=-3.0))
    g = stub_graph_from_polylines([line(0, 0, 300, 0)])
    slow = lane_hypotheses(d, g, CFG, physics=PhysicsConfig(tau_a=3.0))[0]
    fast = lane_hypotheses(d, g, CFG, physics=PhysicsConfig(tau_a=0.5))[0]
    assert slow.x[-1] < fast.x[-1] - 1.0


def test_lane_hypotheses_carry_a_narrow_across_axis():
    hs = lane_hypotheses(car(v=10.0), two_lanes(False), LanePredConfig())
    for h in hs:
        assert h.radius_across is not None and np.all(h.radius_across <= h.radius)
        assert h.radius_across[30] < h.radius[30] / 2


def test_nearest_segments_equals_brute_force():
    """F10: the KD-tree candidate set gives the brute-force nearest_segment answer, with and without heading."""
    g = stub_graph_from_polylines(
        [line(0, 0, 200, 0), line(0, 3.5, 200, 3.5), line(0, 7, 100, 7), line(100, 7, 100, 60)]
    )
    rng = np.random.default_rng(0)
    xy = rng.uniform([-10, -5], [210, 65], size=(300, 2))
    psi = rng.uniform(-np.pi, np.pi, 300)
    a = np.concatenate([s.center[:-1] for s in g.segments.values()])
    b = np.concatenate([s.center[1:] for s in g.segments.values()])
    owner = np.concatenate([np.full(len(s.center) - 1, i) for i, s in g.segments.items()])
    head, ab = np.arctan2(*(b - a).T[::-1]), b - a
    want, want_psi = [], []
    for p, h in zip(xy, psi):
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        dist = np.hypot(*(a + t[:, None] * ab - p).T)
        want.append(owner[np.argmin(dist)])
        near = np.flatnonzero(dist <= dist.min() + 2.0)
        want_psi.append(owner[near[np.argmin(np.abs((head[near] - h + np.pi) % (2 * np.pi) - np.pi))]])
    np.testing.assert_array_equal(g.nearest_segments(xy), want)
    np.testing.assert_array_equal(g.nearest_segments(xy, psi), want_psi)


def test_lane_change_evidence_ignored_while_the_track_is_young():
    c = car(x=20.0, y=1.0, vlat=1.5)  # toward the left marking, fast
    old = dataclasses.replace(c, age_s=1.0)
    young = dataclasses.replace(c, age_s=0.2)
    hs_old, hs_young = (
        lane_hypotheses(old, two_lanes(True), LanePredConfig()),
        lane_hypotheses(young, two_lanes(True), LanePredConfig()),
    )
    assert max(h.y[-1] for h in hs_old) > 2.0  # sanity: an established track shows the cut-in
    assert max(h.y[-1] for h in hs_young) < 1.5 and len(hs_young) == 1
