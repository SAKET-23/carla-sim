import numpy as np

from hybrid_av.eval.synthetic_cutin import make_cutin


def test_cutin_generator_deterministic():
    a, b, c = make_cutin(5), make_cutin(5), make_cutin(6)
    assert a.t_cross == b.t_cross and np.array_equal(a.lane_polyline, b.lane_polyline)
    assert [o.y for o in a.track] == [o.y for o in b.track]
    assert a.t_cross != c.t_cross


def test_cutin_crosses_marking_at_t_cross():
    c = make_cutin(3, dt=0.1)
    marking = c.lane_polyline[0, 1] + 1.75  # target starts beside the marking, on its far side
    ys = np.array([o.y for o in c.track])
    t = np.arange(len(ys)) * 0.1
    i = int(np.argmax(ys <= marking))
    assert abs(t[i] - c.t_cross) <= 0.1 and ys[i - 1] > marking
    assert c.label == 1


def test_cutin_seed_split():
    for seed in range(300):
        c = make_cutin(seed)
        o0 = c.track[0]
        rate = -o0.vy
        speed = float(np.hypot(o0.vx, o0.vy))
        assert 0.2 <= rate <= 1.2 and 8 <= o0.vx <= 20 and speed >= 8
        assert 0.3 <= c.t_cross * rate <= 1.5
