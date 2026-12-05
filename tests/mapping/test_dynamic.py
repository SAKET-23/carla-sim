import math

import numpy as np

from hybrid_av.mapping.dynamic import points_in_boxes, radar_dynamic_cells
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.perception.base import RadarDetection
from hybrid_av.sim.litesim.lidar2d import lidar2d
from hybrid_av.tracking.radar import RadarExtrinsic, sensor_velocity_base
from hybrid_av.types import EgoState, ObjectClass, ObjectState

EXT = {"r0": RadarExtrinsic("r0", 2.0, 0.5, 0.5, 0.0)}
ORIGIN, RES, SHAPE = (-40.0, -40.0), 0.2, (400, 400)


def box(x=0.0, y=0.0, yaw=0.0, z=0.75, length=4.0, width=2.0, height=1.5):
    return ObjectState(1, ObjectClass.CAR, x, y, z, yaw, length, width, height, 0.0, 0.0)


def ego(vx=0.0, r=0.0, psi=0.0):
    return EgoState(0.0, 0.0, 0.0, psi, vx, 0.0, r)


def det_static(e, azimuth=0.0, depth=20.0, altitude=0.0, own_speed=0.0):
    """Radar return of a target with radial speed `own_speed` (away positive); ego motion included as CARLA does."""
    a = EXT["r0"].yaw + azimuth
    u = np.array([math.cos(a), math.sin(a)])
    rel = own_speed * math.cos(altitude) - (sensor_velocity_base(EXT["r0"], e) @ u) * math.cos(altitude)
    return RadarDetection(depth, azimuth, altitude, float(rel), "r0")


def cells(dets, e):
    return radar_dynamic_cells(dets, EXT, e, ORIGIN, RES, SHAPE)


def test_points_inside_inflated_box_masked():
    p = np.array(
        [
            [0, 0, 0.75],
            [2.2, 0, 0.75],
            [2.4, 0, 0.75],
            [0, 1.2, 0.75],
            [0, 1.4, 0.75],
            [0, 0, 1.9],
            [0, 0, 1.7],
        ]
    )
    m = points_in_boxes(p, [box()], inflate=0.3)
    assert m.tolist() == [True, True, False, True, False, False, True]


def test_box_rotation_respected():
    b = box(x=10.0, y=5.0, yaw=math.pi / 2)  # long axis along +y
    p = np.array([[10.0, 7.2, 0.75], [12.2, 5.0, 0.75]])
    assert points_in_boxes(p, [b]).tolist() == [True, False]


def test_radar_static_return_not_dynamic():
    e = ego(vx=10.0)
    assert not cells([det_static(e)], e).any()


def test_radar_approaching_target_marked():
    e = ego(vx=10.0)
    d = det_static(e, own_speed=-5.0)
    m = cells([d], e)
    assert m.sum() == 1
    i, j = np.argwhere(m)[0]
    assert (
        abs(ORIGIN[0] + (i + 0.5) * RES - (2.0 + 20.0)) <= RES
        and abs(ORIGIN[1] + (j + 0.5) * RES - 0.5) <= RES
    )


def test_radar_crossing_target_not_marked():
    e = ego()
    assert not cells(
        [det_static(e, own_speed=0.1)], e
    ).any()  # moving across the line of sight: radial speed ~0


def test_radar_marks_before_track_exists():
    e = ego()
    assert cells([det_static(e, own_speed=3.0)], e).any()  # no tracker involved at all


def test_radar_ego_yaw_rate_static_not_dynamic():
    e = ego(vx=5.0, r=0.3)
    dets = [det_static(e, azimuth=a) for a in (-0.5, 0.0, 0.5)]
    assert not cells(dets, e).any()
    assert cells([det_static(e, own_speed=2.0)], e).any()


def test_radar_height_and_altitude_gates():
    e = ego()
    assert not cells([det_static(e, own_speed=4.0, altitude=math.radians(8))], e).any()
    assert not cells([det_static(e, own_speed=4.0, altitude=math.radians(-4), depth=5.0)], e).any()  # z < 0.2


def test_radar_ego_pose_to_odom():
    e = ego(psi=math.pi / 2)  # sensor looks along +y in odom
    m = cells([det_static(e, own_speed=3.0, depth=10.0)], e)
    i, j = np.argwhere(m)[0]
    assert abs(ORIGIN[0] + (i + 0.5) * RES - (-0.5)) <= RES and abs(ORIGIN[1] + (j + 0.5) * RES - 12.0) <= RES


def test_dynamic_removal_keeps_static_grid_clean():
    """The ghost scenario of test_moving_box_ghosts_below_2pct, with tracked-box points masked from the hits."""
    walls = [
        ObjectState(100 + i, ObjectClass.UNKNOWN, x, y, 1.5, 0.0, lx, ly, 3.0, 0.0, 0.0)
        for i, (x, y, lx, ly) in enumerate([(25, 0, 1, 50), (-25, 0, 1, 50), (0, 25, 50, 1), (0, -25, 50, 1)])
    ]
    e, mount, org = ego(), 0.7, np.array([0.0, 0.0, 0.7])

    def scan(g, objs, tracks):
        pts, _ = lidar2d(e, objs, slabs=((0.5, 0.9),), mount_z=mount)
        p = np.c_[pts[:, :2], np.full(len(pts), mount)]
        g.update(p, org, ~points_in_boxes(p, tracks))

    g, base, swept = VoxelGrid(), VoxelGrid(), np.zeros((400, 400, 32), bool)
    for step in range(60):
        car = ObjectState(1, ObjectClass.CAR, -30.0 + step, 6.0, 0.75, 0.0, 4.5, 2.0, 1.5, 10.0, 0.0)
        scan(g, [*walls, car], [car])
        swept |= g.occupied()
    for _ in range(60):
        scan(base, walls, [])
    for _ in range(10):
        scan(g, walls, [])
    ghosts = swept & ~base.occupied()
    assert (g.occupied() & ghosts).sum() <= 0.02 * max(ghosts.sum(), 1)
    assert ghosts.sum() == 0  # masked car points never marked any cell that the walls-only map leaves free


def test_prefilter_matches_full_box_test():
    rng = np.random.default_rng(1)
    p = rng.uniform(-15, 15, (5000, 3))
    p[:, 2] = rng.uniform(-0.5, 3.0, 5000)
    tr = [
        box(*rng.uniform(-8, 8, 2), rng.uniform(-3.2, 3.2), 0.75, rng.uniform(0.5, 6), rng.uniform(0.5, 2.5))
        for _ in range(12)
    ]
    ref = np.zeros(len(p), bool)
    for t in tr:  # direct oriented-box test on every point
        d = p - [t.x, t.y, t.z]
        u = math.cos(t.yaw) * d[:, 0] + math.sin(t.yaw) * d[:, 1]
        v = -math.sin(t.yaw) * d[:, 0] + math.cos(t.yaw) * d[:, 1]
        ref |= (
            (abs(u) <= t.length / 2 + 0.3)
            & (abs(v) <= t.width / 2 + 0.3)
            & (abs(d[:, 2]) <= t.height / 2 + 0.3)
        )
    assert ref.sum() > 100 and (points_in_boxes(p, tr) == ref).all()


def test_radar_noise_gate_is_k_sigma():
    """Static returns with the stated 0.25 m/s Doppler noise: false dynamic below 1 %; a 1 m/s target is still marked."""
    rng = np.random.default_rng(0)
    e = ego(vx=10.0)
    n = 4000
    dets = []
    for i in range(n):
        d = det_static(e, azimuth=rng.uniform(-0.5, 0.5), depth=rng.uniform(10, 30))
        dets.append(RadarDetection(d.depth, d.azimuth, d.altitude, d.velocity + rng.normal(0, 0.25), "r0"))
    marked = sum(radar_dynamic_cells([d], EXT, e, ORIGIN, RES, SHAPE).any() for d in dets)
    assert marked / n < 0.01
    assert cells([det_static(e, own_speed=-1.0)], e).any()
