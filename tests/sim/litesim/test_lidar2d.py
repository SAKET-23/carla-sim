import math

import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.actors import ActorManager
from hybrid_av.sim.litesim.lidar2d import lidar2d
from hybrid_av.types import EgoState, ObjectClass, ObjectState

EGO = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def box(id_, x, y, yaw=0.0, length=4.0, width=2.0, height=1.5):
    return ObjectState(id_, ObjectClass.CAR, x, y, height / 2, yaw, length, width, height, 0.0, 0.0)


def centre_ray(pts, n_rays):
    """Points hit by the ray at azimuth 0 (ray 0 starts at -pi, so index n/2)."""
    return pts[np.isclose(np.arctan2(pts[:, 1], pts[:, 0]), 0.0, atol=1e-9)]


def test_centre_ray_hits_box_at_expected_range():
    pts, _ = lidar2d(EGO, [box(1, 10.0, 0.0)], n_rays=720, slabs=((0.0, 0.8),))
    hit = centre_ray(pts, 720)
    assert len(hit) == 1
    assert abs(hit[0, 0] - 8.0) < 1e-6 and abs(hit[0, 1]) < 1e-6


def test_nearer_box_occludes():
    pts, ids = lidar2d(EGO, [box(2, 20.0, 0.0), box(1, 10.0, 0.0)], slabs=((0.0, 0.8),))
    sel = np.isclose(np.arctan2(pts[:, 1], pts[:, 0]), 0.0, atol=1e-9)
    assert ids[sel].tolist() == [1]
    assert abs(pts[sel][0, 0] - 8.0) < 1e-6


def test_slab_height_filter():
    objs = [box(1, 10.0, 0.0, height=1.0)]
    n = []
    for s in ((0.0, 0.8), (0.8, 1.6), (1.6, 2.4)):
        pts, _ = lidar2d(EGO, objs, slabs=(s,))
        n.append(len(pts))
    assert n[0] > 0 and n[1] > 0 and n[2] == 0
    pts, _ = lidar2d(EGO, objs)
    assert np.allclose(sorted(set(np.round(pts[:, 2], 6))), [0.4 - 1.9, 1.2 - 1.9])


def test_no_return_beyond_max_range():
    pts, ids = lidar2d(EGO, [box(1, 60.0, 0.0)], max_range=50.0)
    assert len(pts) == 0 and len(ids) == 0
    pts, _ = lidar2d(EGO, [box(1, 60.0, 0.0)], max_range=100.0)
    assert len(pts) > 0


def test_yawed_box():
    # 45 deg square-ish box (4x4) at 10 m: nearest corner on the x axis at 10 - 2*sqrt(2)
    pts, _ = lidar2d(EGO, [box(1, 10.0, 0.0, yaw=math.pi / 4, width=4.0)], slabs=((0.0, 0.8),))
    hit = centre_ray(pts, 720)
    assert abs(hit[0, 0] - (10.0 - 2.0 * math.sqrt(2.0))) < 1e-6


def test_ego_yaw_rotates_frame():
    ego = EgoState(0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0)
    pts, _ = lidar2d(ego, [box(1, 0.0, 10.0)], slabs=((0.0, 0.8),))
    # world +y is ahead of the ego now; a box at world (0, 10) is straight ahead (+x)
    assert abs(centre_ray(pts, 720)[0, 0] - 9.0) < 1e-6
    pts, _ = lidar2d(ego, [box(1, -10.0, 0.0)], slabs=((0.0, 0.8),))
    # world -x is to the ego's left: appears at +y
    assert pts[:, 1].min() > 5.0


def test_noise_is_seed_deterministic():
    objs = [box(1, 10.0, 0.0)]
    a, _ = lidar2d(EGO, objs, noise_std=0.05, rng=np.random.default_rng(3))
    b, _ = lidar2d(EGO, objs, noise_std=0.05, rng=np.random.default_rng(3))
    c, _ = lidar2d(EGO, objs, noise_std=0.05, rng=np.random.default_rng(4))
    clean, _ = lidar2d(EGO, objs)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(a, clean)


def test_ids_match_objects():
    pts, ids = lidar2d(EGO, [box(7, 10.0, 0.0), box(9, -10.0, 0.0)])
    assert len(ids) == len(pts) and ids.dtype.kind == "i"
    assert set(ids.tolist()) == {7, 9}
    assert set(ids[pts[:, 0] > 0].tolist()) == {7}
    assert set(ids[pts[:, 0] < 0].tolist()) == {9}


def test_litesim_car_z_is_box_centre_and_seen_by_low_slab():
    route = RouteBuilder.straight(400, 13.89)
    sc = Scenario(
        "t",
        0,
        route,
        None,
        (),
        1.0,
        (
            ScriptedActor(
                1,
                ObjectClass.CAR,
                "lead",
                {"s0": 30, "v_cruise": 0, "brake_t": 99.0, "brake_to": 0.0, "brake_decel": 4.0},
            ),
        ),
        (),
        (),
        600,
        10,
    )
    car = ActorManager(sc, route, np.random.default_rng(0)).step(0.0, 0.05, EGO, 0.0)[0]
    assert car.z == car.height / 2
    pts, ids = lidar2d(EGO, [car], slabs=((0.4, 0.6),))
    assert len(pts) > 0 and set(ids.tolist()) == {1}


def test_noisy_ranges_clipped_to_max_range():
    pts, _ = lidar2d(EGO, [box(1, 10.0, 0.0)], max_range=8.0, noise_std=5.0, rng=np.random.default_rng(0))
    assert np.hypot(pts[:, 0], pts[:, 1]).max() <= 8.0 and np.hypot(pts[:, 0], pts[:, 1]).min() >= 0.0
