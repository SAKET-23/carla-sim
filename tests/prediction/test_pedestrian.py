import numpy as np

from hybrid_av.prediction.pedestrian import PedestrianConfig, RoadEdge, predict_pedestrian
from hybrid_av.types import ObjectClass, ObjectState, TrackDetail

CFG = PedestrianConfig(
    cross_speed=1.4, cross_angle=np.pi / 4, slow_speed=0.5, p_continue=0.1, p_stop=0.68, p_cross=0.22
)  # the A5 design values, independent of the fitted defaults


# road occupies y > 0, pedestrians stand at y < 0; normal points from the pedestrian towards the road
Kerb = lambda: RoadEdge(lambda x, y: abs(y), lambda x, y: (0.0, 1.0))


def ped(y, vx, vy, ax=0.0, var_v=0.1):
    obj = ObjectState(2, ObjectClass.PEDESTRIAN, 0.0, y, 0.0, 0.0, 0.5, 0.5, 1.7, vx, vy, ax=ax)
    P = np.eye(7) * 0.1
    P[3, 3] = var_v
    return TrackDetail(obj, np.zeros(7), P, np.array([1.0, 0, 0]), 0.9, False)


def test_walking_away_has_no_cross():
    hs = predict_pedestrian(ped(-1.0, 0.0, -1.4), Kerb(), CFG)
    assert len(hs) == 1 and hs[0].prob == 1.0


def test_waiting_at_kerb_has_cross_and_stop():
    hs = predict_pedestrian(ped(-1.0, 0.0, 0.0), Kerb(), CFG)
    assert len(hs) == 3
    cross = hs[2]
    np.testing.assert_allclose(cross.y[-1], -1.0 + 1.4 * 3.0, atol=1e-9)
    np.testing.assert_allclose(hs[1].y, -1.0)  # stop stays put


def test_walking_towards_road_crosses_not_stops():
    hs = predict_pedestrian(ped(-2.0, 0.0, 1.4), Kerb(), CFG)
    assert len(hs) == 2  # continue + cross, no stop


def test_no_road_info_two_hypotheses():
    hs = predict_pedestrian(ped(-1.0, 1.0, 0.0), None, CFG)
    assert len(hs) == 2
    np.testing.assert_allclose(hs[0].x[-1], 3.0, atol=1e-9)
    np.testing.assert_allclose(hs[1].x, 0.0)


def test_continue_radius_grows_and_caps():
    h = predict_pedestrian(ped(-1.0, 1.0, 0.0), None, CFG, steps=50)[0]
    np.testing.assert_allclose(h.radius[:3], [0.3, 0.38, 0.46])
    assert h.radius[-1] == CFG.r_cap


def test_pedestrian_probabilities_sum_to_one():
    for args, road in [
        ((-1.0, 0, 0), Kerb()),
        ((-2.0, 0, 1.4), Kerb()),
        ((-1.0, 1, 0), None),
        ((-1.0, 0, -1.4), Kerb()),
    ]:
        hs = predict_pedestrian(ped(*args), road, CFG)
        assert abs(sum(h.prob for h in hs) - 1.0) < 1e-12
        assert all(h.x.shape == (31,) for h in hs)


def test_standing_walker_with_noisy_speed_still_gets_cross():
    # tracked speed 0.8 m/s away from the road, but its sigma is 0.7 m/s: consistent with standing at the kerb
    assert len(predict_pedestrian(ped(-1.0, 0.0, -0.8, var_v=0.5), Kerb(), CFG)) == 3


def test_confident_walk_away_has_no_cross_even_with_the_same_speed():
    assert len(predict_pedestrian(ped(-1.0, 0.0, -0.8, var_v=0.0025), Kerb(), CFG)) == 1
