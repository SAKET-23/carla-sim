import math

import numpy as np

from hybrid_av.eval.synthetic_targets import biased_pose, make_scenario, yaw_rate_bias
from hybrid_av.geometry import world_to_base


def _speed(o):
    return math.hypot(o.vx, o.vy)


def test_deterministic_in_seed():
    a, b, c = (make_scenario("crossing", s) for s in (1, 1, 2))
    xs = lambda sc: np.array([bx.x for f in sc.boxes for bx in f])
    assert np.array_equal(xs(a), xs(b))
    assert not np.array_equal(xs(a), xs(c))


def test_noise_sigma_matches_config():
    res = []
    for seed in range(200):
        sc = make_scenario("straight_turn_brake", seed)
        for ego, gt, boxes in zip(sc.ego, sc.gt, sc.boxes):
            p = world_to_base(np.array([gt[0].x, gt[0].y]), ego)
            res += [boxes[0].x - p[0], boxes[0].y - p[1]]
    assert abs(np.std(res) / 0.3 - 1) < 0.05


def test_straight_turn_brake_segments():
    sc = make_scenario("straight_turn_brake", 0)
    t = sc.t
    g = [f[0] for f in sc.gt]
    sp = np.array([_speed(o) for o in g])
    yr = np.array([o.yaw_rate for o in g])
    s1, s2, s3 = (t < 4 - 1e-9), (t >= 4) & (t < 8 - 1e-9), t >= 8
    assert np.allclose(sp[s1], 15, atol=1e-9) and np.allclose(yr[s1], 0)
    assert np.allclose(sp[s2], 15, atol=1e-9) and np.allclose(yr[s2], 0.3)
    assert np.allclose(yr[s3], 0)
    assert np.isclose(sp[s3][0], 15, atol=0.2) and np.isclose(sp[-1], 3, atol=0.2)
    assert np.all(np.diff(sp[s3]) < 0) and sp.min() > 2.9
    assert np.isclose(g[-1].ax * math.cos(g[-1].yaw) + g[-1].ay * math.sin(g[-1].yaw), -3)


def test_occlusion_gap_one_second():
    sc = make_scenario("occlusion", 0)
    empty = [i for i, b in enumerate(sc.boxes) if len(b) == 0]
    assert len(empty) == 20 and empty == list(range(empty[0], empty[0] + 20))


def test_truth_position_is_continuous():
    for kind in ("straight_turn_brake", "crossing", "occlusion", "clutter"):
        sc = make_scenario(kind, 0)
        p = np.array([[o.x, o.y] for g in sc.gt for o in g]).reshape(len(sc.gt), -1, 2)
        step = np.linalg.norm(np.diff(p, axis=0), axis=2).max()
        assert step <= 15.2 * 0.05 + 0.05, (kind, step)


def test_biased_pose_constant_yaw_rate_bias_seeded():
    sc = make_scenario("crossing", 0)
    b = yaw_rate_bias(3)
    assert b == yaw_rate_bias(3) and b != yaw_rate_bias(4) and b != 0.0
    for e in (sc.ego[0], sc.ego[100], sc.ego[-1]):
        n = biased_pose(e, b)
        assert math.isclose(n.psi - e.psi, b * e.t) and math.isclose(n.r - e.r, b)
        assert (n.x, n.y, n.vx) == (e.x, e.y, e.vx)  # only the heading side is biased
