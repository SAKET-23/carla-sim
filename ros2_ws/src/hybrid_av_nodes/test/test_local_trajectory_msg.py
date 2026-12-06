import math

import numpy as np
import pytest
from hybrid_av_nodes import convert as C

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.types import ConstraintSpec, LanePlan, LocalTrajectory, Maneuver


def traj(specs=()):
    t = np.arange(41) * 0.1
    z = np.zeros(41)
    return LocalTrajectory(t, t * 5, z + 1.0, z + 0.1, z + 5.0, z, z, "ok", 3.5, 12.35,
                           z + 1.5, z - 1.5, tuple(specs))  # fmt: skip


def test_local_trajectory_message_roundtrip():
    specs = (ConstraintSpec(7, 1, "keep_left", 20.0, 0.5, 2.0), ConstraintSpec(8, 0, "yield", 30.0, 0.0, 4.0))
    m = C.ns_local_trajectory()
    C.fill_local_trajectory(m, traj(specs), 0.1, C.ns_constraint_spec)
    b = C.local_trajectory_from_msg(m)
    assert all(len(a) == 41 for a in (m.x, m.y, m.psi, m.v, m.kappa, m.a, m.d_left, m.d_right))
    assert np.isfinite(b.d_left).all() and np.isfinite(b.d_right).all()
    assert b.t0 == pytest.approx(12.35, abs=1e-9) and b.status == "ok"
    np.testing.assert_allclose(b.t, traj().t, atol=1e-6)
    assert b.specs == specs


def test_constraint_spec_kind_mapping():
    for k, code in (("yield", 0), ("keep_left", 1), ("keep_right", 2)):
        m = C.ns_local_trajectory()
        C.fill_local_trajectory(m, traj([ConstraintSpec(1, 0, k, 1.0, 0.0, 1.0)]), 0.1, C.ns_constraint_spec)
        assert m.specs[0].kind == code
        assert C.local_trajectory_from_msg(m).specs[0].kind == k


def test_maneuver_none_is_nan_and_lane_plan_windows():
    m = C.ns_maneuver()
    C.fill_maneuver(m, Maneuver("LANE_FOLLOW", 3, 10.0, None))
    assert math.isnan(m.s_stop) and math.isnan(m.s_deadline) and m.target_lane == 3
    C.fill_maneuver(m, Maneuver("STOP_FOR_SIGNAL", 3, 0.0, 40.0, True, 55.0))
    assert (m.s_stop, m.s_deadline, m.allow_leave_lane) == (40.0, 55.0, True)
    p = C.ns_lane_plan()
    r = RouteBuilder.straight(100.0, 10.0)
    C.fill_lane_plan(p, LanePlan((1, 2), r, ("follow", "lane_change_left"), (90.0, 1.0), ((10.0, 60.0, 5),)))
    assert list(p.segment_ids) == [1, 2] and list(p.window_lane) == [5]
    assert (list(p.window_s_start), list(p.window_s_end)) == ([10.0], [60.0])
    assert (p.goal.x, p.goal.y) == (90.0, 1.0) and len(p.route.x) > 2
