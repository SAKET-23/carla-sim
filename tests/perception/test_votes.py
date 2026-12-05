import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.perception.votes import VOTE_CLASSES, box_votes, thermal_vote, vote_posterior
from hybrid_av.sensors.calibration import Pinhole
from hybrid_av.types import ObjectClass

CAM = Pinhole(200.0, 200.0, 160.0, 120.0, 320, 240)
# base_link (x fwd, y left, z up) -> optical (x right, y down, z fwd)
T = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
BOX = Box3D(10.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0, ObjectClass.CAR, 0.9)
UNIFORM = np.full(4, 0.25)


def test_box_votes_sum():
    ids = np.full((240, 320), 2, np.uint8)
    np.testing.assert_allclose(box_votes(BOX, ids, CAM, T), [0, 0, 1, 0, 0, 0, 0, 0])


def test_box_votes_ignores_nearer_occluder():
    ids = np.full((240, 320), 4, np.uint8)  # static_obstacle everywhere
    ids[:, :160] = 2
    depth = np.full((240, 320), 12.0, np.float32)  # box front face is at 8 m: 12 m is not nearer
    depth[:, 160:] = 6.5  # 1.5 m nearer than the front face: occluder
    v = box_votes(BOX, ids, CAM, T, depth)
    assert v[2] == 1.0 and v[4] == 0.0


def test_thermal_vote_pedestrian():
    ped = Box3D(10.0, 0.0, 0.9, 0.6, 0.6, 1.8, 0.0, ObjectClass.PEDESTRIAN, 0.9)
    warm, cold = np.full((240, 320), 200, np.uint8), np.full((240, 320), 20, np.uint8)
    assert thermal_vote(ped, warm, CAM, T, 128) > 0.5
    assert thermal_vote(ped, cold, CAM, T, 128) < 0.1


def test_vote_nan_when_no_pixels():
    behind = Box3D(-10.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0, ObjectClass.CAR, 0.9)
    assert np.isnan(box_votes(behind, np.zeros((240, 320), np.uint8), CAM, T)).all()
    assert np.isnan(thermal_vote(behind, np.zeros((240, 320), np.uint8), CAM, T, 128))


def test_posterior_person_vote_raises_pedestrian():
    p = vote_posterior(UNIFORM, np.array([0, 1, np.nan]), eps=0.2, floor=0.02)
    i = VOTE_CLASSES.index
    assert abs(p[i(ObjectClass.PEDESTRIAN)] - 0.4808) < 1e-3 and abs(p[i(ObjectClass.CAR)] - 0.0192) < 1e-3
    assert VOTE_CLASSES[int(np.argmax(p))] == ObjectClass.PEDESTRIAN


def test_posterior_cold_thermal_vote_counts():
    p = vote_posterior(UNIFORM, np.array([0, 1, 0]), eps=0.2, floor=0.02)
    assert abs(p[VOTE_CLASSES.index(ObjectClass.PEDESTRIAN)] - 0.4167) < 1e-3


def test_posterior_floor_keeps_recovery_possible():
    p = UNIFORM
    for _ in range(20):
        p = vote_posterior(p, np.array([0, 1, np.nan]), 0.2, 0.02)
    p = vote_posterior(p, np.array([1, 0, np.nan]), 0.2, 0.02)
    assert p.min() >= 0.018
