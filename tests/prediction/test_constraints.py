import dataclasses

import numpy as np

from hybrid_av.mpc.constraints import spec_rows
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.mpc.corridor import resample_predictions
from hybrid_av.prediction.physics import PhysicsConfig, rollout_physics
from hybrid_av.types import (
    ConstraintSpec,
    EgoState,
    ObjectClass,
    ObjectState,
    PredictedObject,
    TrackDetail,
)
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import straight_reference

P = VehicleParams()
CFG = dataclasses.replace(MPCConfig(), obstacle_rows="spec")
N, DT = CFG.N, CFG.dt
NODES = np.arange(N + 1) * DT  # ego.t = 0, nodes 0..N as the controller resamples them
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)
REF = straight_reference(EGO, 6.0)
SIZE = (4.5, 1.9, 1.5)


def _detail(v=8.0, y=3.5):
    x = np.array([10.0, y, 0.0, v, 0.0, 0.0, 0.0])
    obj = ObjectState(1, ObjectClass.CAR, 10.0, y, 0.0, 0.0, *SIZE[:2], SIZE[2], v, 0.0)
    return TrackDetail(
        obj, x, np.diag([0.25, 0.25, 0.1, 0.5, 0.01, 0.01, 0.1]), np.array([1.0, 0, 0]), 0.9, False
    )


def _rows(preds, objs=(), kind="keep_right"):
    sp = [ConstraintSpec(1, 0, kind, 0.0, 0.0, 1.0)]
    res = resample_predictions(preds, NODES[1], NODES[1:]) if False else preds
    return spec_rows(sp, REF, objs, NODES[1], NODES[1:], P.length, P.width, CFG, res)


def _po(h):
    return PredictedObject(1, ObjectClass.CAR, SIZE, (h,))


def test_radius_widens_clearance():
    h0 = rollout_physics(_detail(), PhysicsConfig())
    t = np.arange(31) * 0.1
    ramp = 0.5 * t / t[-1] + 0.2
    h0 = dataclasses.replace(h0, radius=np.zeros(31), radius_across=None)
    h1 = dataclasses.replace(h0, radius=ramp)
    res = lambda h: resample_predictions([_po(h)], 0.0, NODES + DT)
    H0, H1 = _rows(res(h0)), _rows(res(h1))
    node_r = np.interp(NODES + DT, t, ramp)[1:]  # row i is node i + 1
    assert np.all(np.any(H0[:, 0, :2], axis=1)) and np.allclose(H0[:, 0, :2], H1[:, 0, :2])
    np.testing.assert_allclose(H0[:, 0, 2] - H1[:, 0, 2], node_r, atol=1e-12)  # keep_right: c = n.p - D
    # an ellipse: the row reads the semi-axis projected on the normal n = (0, 1): across for heading 0, along for 90 deg
    ra, rc = 3.0 * ramp + 0.1, 0.5 * ramp
    at = lambda f: np.interp(NODES + DT, t, f)[1:]
    for psi, want in ((0.0, at(rc)), (np.pi / 2, at(ra)), (np.pi / 4, np.hypot(at(ra), at(rc)) / np.sqrt(2))):
        hp = dataclasses.replace(
            h0, psi=np.full(31, psi)
        )  # the footprint support also turns with psi: same base
        He = _rows(res(dataclasses.replace(hp, radius=ra, radius_across=rc)))
        np.testing.assert_allclose(_rows(res(hp))[:, 0, 2] - He[:, 0, 2], want, atol=1e-12)


def test_ellipse_narrow_across_lane():
    """A car predicted straight in the adjacent lane (3.5 m left, along radius 4 m): the isotropic radius pushes the
    ego's lateral bound out of its own lane, the ellipse's across semi-axis does not."""
    h = dataclasses.replace(rollout_physics(_detail(y=3.5), PhysicsConfig()), radius=np.full(31, 4.0))
    iso = _rows(resample_predictions([_po(h)], 0.0, NODES + DT))[:, 0]
    ell = _rows(
        resample_predictions([_po(dataclasses.replace(h, radius_across=np.full(31, 0.3)))], 0.0, NODES + DT)
    )[:, 0]
    assert np.all(iso[:, 2] < 0.0)  # row 0*X + 1*Y <= c: the ego, at y = 0, is infeasible
    assert np.all(ell[:, 2] > 0.0)  # lane centre stays feasible


def test_equal_to_constant_velocity_for_straight_hypothesis():
    d = _detail()
    h = dataclasses.replace(
        rollout_physics(d, PhysicsConfig()), radius=np.zeros(31), radius_across=np.zeros(31)
    )
    cv = _rows((), [d.obj], "keep_right")
    pr = _rows(resample_predictions([_po(h)], 0.0, NODES + DT))
    np.testing.assert_allclose(pr, cv, atol=1e-9)


def test_physics_rollout_feeds_solve():
    h = rollout_physics(_detail(), PhysicsConfig())
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0)
    sp = [ConstraintSpec(1, 0, "keep_right", 0.0, 0.0, 1.0)]
    r = BicycleMPC(P, CFG).solve(ego, straight_reference(ego, 8.0), 1.0, predictions=[_po(h)], specs=sp)
    assert r.status in ("solved", "solved_inaccurate") and np.all(np.isfinite(r.predicted))
    assert np.isfinite([r.control.delta, r.control.ax, r.cost]).all()
