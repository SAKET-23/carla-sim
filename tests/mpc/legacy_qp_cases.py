"""20 fixed single-solve cases; the QP hashes in tests/fixtures/mpc_legacy_qp_hashes.json were taken before the spec-row change."""

import hashlib

import numpy as np

from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import circle_reference, straight_reference


def _car(i, x, y, yaw, vx, vy):
    return ObjectState(i, ObjectClass.CAR, x, y, 0.0, yaw, 4.7, 1.9, 1.5, vx, vy)


_OBS = [
    _car(1, 25.0, 0.0, 0.0, 0.0, 0.0),
    _car(2, 18.0, -6.0, np.pi / 2, 0.0, 8.0),  # crossing
    _car(3, 30.0, 3.5, 0.0, 6.0, 0.0),
    _car(4, 12.0, 5.0, -np.pi / 2, 0.0, -3.0),
]


def legacy_cases() -> list[dict]:
    cases = []
    for i in range(20):
        cases.append(
            {
                "ref": "straight" if i % 2 == 0 else "circle",
                "v": 6.0 + (i % 5),
                "n_obs": i % 5,
                "mu": 1.0 if i % 3 else 0.35,
                "brake": i % 4 == 3,
                "y0": 0.1 * (i % 3),
            }
        )
    return cases


def capture(case: dict):
    """One solve from a fresh BicycleMPC; returns (P, A, q, l, u, control)."""
    cfg, p = MPCConfig(), VehicleParams()
    mpc = BicycleMPC(p, cfg)
    ego = EgoState(0.0, 0.0, case["y0"], 0.0, case["v"], 0.0, 0.0)
    ref = (
        straight_reference(ego, case["v"])
        if case["ref"] == "straight"
        else circle_reference(ego, 40.0, case["v"])
    )
    got = []
    orig = mpc.qp.build

    def rec(*a, **k):
        out = orig(*a, **k)
        got.append(out)
        return out

    mpc.qp.build = rec
    res = mpc.solve(ego, ref, case["mu"], obstacles=_OBS[: case["n_obs"]], brake_request=case["brake"])
    P, q, A, l, u = got[0]  # QPBuilder.build order
    return P, A, q, l, u, (res.control.delta, res.control.ax)


def qp_hash(P, A, q, l, u) -> str:
    h = hashlib.sha256()
    for a, dt in (
        (P.data, "<f8"), (P.indices, "<i4"), (P.indptr, "<i4"),
        (A.data, "<f8"), (A.indices, "<i4"), (A.indptr, "<i4"),
        (q, "<f8"), (l, "<f8"), (u, "<f8"),
    ):  # fmt: skip
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.hexdigest()
