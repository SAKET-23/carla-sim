import math

import numpy as np
import pytest

from hybrid_av.eval.synthetic_targets import FRONT
from hybrid_av.geometry import base_to_world, world_to_base
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.tracking import tracker as tracker_mod
from hybrid_av.tracking.radar import (
    compensated_range_rate,
    radar_ego_jacobian,
    radar_h7,
    radar_jacobian7,
    sensor_velocity_base,
)
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass
from tests.tracking import make_cv_reference

EGO0 = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _box(x, y, yaw=0.0):
    return Box3D(x, y, 0.8, 4.5, 1.8, 1.6, yaw, ObjectClass.CAR, 1.0)


def _moving_tracker(scans=20):
    """IMM tracker on a target at (20, 0) moving diagonally at 45 deg, 8.5 m/s, ego at rest."""
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    for k in range(scans):
        t = 0.05 * k
        tr.predict(t)
        tr.update_boxes(t, [_box(20 + 6 * t, 6 * t, math.pi / 4)], EGO0)
    return tr, 0.05 * (scans - 1)


def _det(tr, dr=0.0, offset=0.0):
    """Radar return on the track (ego at rest, so compensated rate == measured), rate off by `offset`."""
    x = tr.track_details()[0].x
    d = x[:2] - np.array([FRONT.x, FRONT.y])
    return RadarDetection(
        float(np.hypot(*d)) + dr,
        math.atan2(d[1], d[0]),
        0.0,
        radar_h7(x, np.array([FRONT.x, FRONT.y])) + offset,
        "front",
    )


def test_radar_jacobian7_fd():
    x = np.array([12.0, -3.0, 0.8, 7.0, 0.6, 0.1, 0.5])
    s = np.array([2.4, 0.3])
    J = radar_jacobian7(x, s)
    assert J.shape == (1, 7)
    eps = 1e-6
    fd = np.array([(radar_h7(x + eps * e, s) - radar_h7(x - eps * e, s)) / (2 * eps) for e in np.eye(7)])
    np.testing.assert_allclose(J[0], fd, atol=1e-6)


def test_radar_static_target_ego_turning():
    target, r, dt = np.array([30.0, 6.0]), 0.3, 0.05
    errs = {}
    for radar_on in (False, True):
        rng = np.random.default_rng(0)
        tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
        ego_x = ego_y = ego_psi = 0.0
        for k in range(120):
            ego = EgoState(k * dt, ego_x, ego_y, ego_psi, 10.0, 0.0, r)
            tr.predict(ego.t)
            p = world_to_base(target, ego) + rng.normal(scale=0.3, size=2)
            tr.update_boxes(ego.t, [_box(p[0], p[1])], ego)
            if radar_on:
                d = world_to_base(target, ego) - np.array([FRONT.x, FRONT.y])
                u = d / np.hypot(*d)
                rel = float(-sensor_velocity_base(FRONT, ego) @ u)  # static target
                tr.update_radar(
                    ego.t,
                    [RadarDetection(float(np.hypot(*d)), math.atan2(d[1], d[0]), 0.0, rel, "front")],
                    ego,
                )
            ego_x += 10.0 * math.cos(ego_psi) * dt
            ego_y += 10.0 * math.sin(ego_psi) * dt
            ego_psi += r * dt
        o = tr.tracks()[0]
        errs[radar_on] = math.hypot(o.vx, o.vy)
    assert errs[True] < 0.2, errs


def test_radar_one_update_per_scan(monkeypatch):
    tr, t = _moving_tracker()
    calls = []
    real = tracker_mod.imm_update_batch
    monkeypatch.setattr(
        tracker_mod, "imm_update_batch", lambda x, *a, **k: calls.append(len(x)) or real(x, *a, **k)
    )
    dets = [_det(tr, dr=0.1 * i, offset=0.3) for i in range(3)]
    tr.update_radar(t, dets, EGO0)
    assert calls == [1]  # one batched call holding one track


def test_radar_ego_cov_inflates_R():
    dv = []
    for cov in (None, np.eye(3) * 25.0):
        tr, t = _moving_tracker()
        v0 = tr.track_details()[0].x[3]
        tr.update_radar(t, [_det(tr, offset=0.8)], EGO0, cov)
        dv.append(abs(tr.track_details()[0].x[3] - v0))
    assert dv[0] > 0 and dv[1] < dv[0]


def test_radar_track_at_sensor_skipped():
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    tr.predict(0.0)
    tr.update_boxes(0.0, [_box(2.4, 0.1)], EGO0)
    x0 = tr._tracks[0].imm.x.copy()
    tr.update_radar(0.0, [RadarDetection(0.1, 0.0, 0.0, 1.0, "front")], EGO0)
    np.testing.assert_array_equal(tr._tracks[0].imm.x, x0)


def test_radar_cv_path_unchanged():
    d = np.load(make_cv_reference.PATH)
    np.testing.assert_allclose(make_cv_reference.replay(d, True), d["cv_radar_on"], rtol=0, atol=1e-12)


def test_radar_ego_jacobian_matches_finite_differences():
    """Residual (compensated rate - predicted rate) against ego (x, y, psi, r), mount offset and turning ego."""
    import dataclasses

    x = np.array([30.0, 12.0, 0.0, 9.0, 0.7, 0.0, 0.0])
    ego = EgoState(0.0, 1.0, -2.0, 0.4, 10.0, 0.3, 0.25)
    ext = dataclasses.replace(FRONT, y=0.8, yaw=0.2)
    det = RadarDetection(31.0, 0.35, 0.0, -2.0, "front")

    def resid(e):
        sw = base_to_world(np.array([[ext.x, ext.y]]), e)[0]
        return compensated_range_rate(det, ext, e) - radar_h7(x, sw)

    sw0 = base_to_world(np.array([[ext.x, ext.y]]), ego)[0]
    J = radar_ego_jacobian(radar_jacobian7(x, sw0), ext, det, ego)
    assert J.shape == (1, 4)
    for i, f in enumerate(("x", "y", "psi", "r")):
        h = 1e-6
        up, dn = (dataclasses.replace(ego, **{f: getattr(ego, f) + s * h}) for s in (1, -1))
        assert J[0, i] == pytest.approx((resid(up) - resid(dn)) / (2 * h), abs=1e-6)
    assert abs(J[0, 2]) > 1e-3 and abs(J[0, 3]) > 1e-3


def test_radar_ego_cov_heading_term_inflates_R():
    dv = []
    for var in (0.0, 0.25):
        tr, t = _moving_tracker()
        v0 = tr.track_details()[0].x[3]
        tr.update_radar(t, [_det(tr, offset=0.8)], EGO0, np.diag([0.0, 0.0, var, 0.0]))
        dv.append(abs(tr.track_details()[0].x[3] - v0))
    assert dv[1] < dv[0]
