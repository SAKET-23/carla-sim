"""20 fixed single-solve cases; the QPs in tests/fixtures/mpc_legacy_qp.npz were taken before the spec-row change.

Compared with a tolerance, not a hash: the matrices come out of BLAS/expm products that differ in the last bits across
architectures (measured on amd64 vs arm64: see test_legacy_qp_bit_identical). Regenerate only on an intended change:
`uv run python -m tests.mpc.legacy_qp_cases`."""

from pathlib import Path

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


_FIELDS = ("P.data", "P.indices", "P.indptr", "A.data", "A.indices", "A.indptr", "q", "l", "u")
QP_FIXTURE = Path(__file__).parents[1] / "fixtures" / "mpc_legacy_qp.npz"


def qp_arrays(P, A, q, l, u) -> list[np.ndarray]:
    return [P.data, P.indices, P.indptr, A.data, A.indices, A.indptr, q, l, u]


def assert_legacy_qp(i, case, rtol=1e-9, atol=1e-9) -> float:
    """The sparsity pattern is identical and the values agree to rtol/atol; returns the max abs difference."""
    ref = np.load(QP_FIXTURE)
    P, A, q, l, u, ctl = capture(case)
    worst = 0.0
    for name, a in zip(_FIELDS, qp_arrays(P, A, q, l, u)):
        want = ref[f"{i}/{name}"]
        assert a.shape == want.shape, (i, name)
        if name.endswith(("indices", "indptr")):
            assert np.array_equal(a, want), (i, name)
        else:
            assert np.allclose(a, want, rtol=rtol, atol=atol), (i, name)
            fin = np.isfinite(want)
            worst = max(worst, float(np.max(np.abs(a[fin] - want[fin]), initial=0.0)))
    assert np.allclose(ctl, ref[f"{i}/control"], atol=1e-6), i
    return worst


if __name__ == "__main__":
    out = {}
    for i, case in enumerate(legacy_cases()):
        *mats, ctl = capture(case)
        out |= {f"{i}/{n}": a for n, a in zip(_FIELDS, qp_arrays(*mats))} | {f"{i}/control": np.array(ctl)}
    np.savez_compressed(QP_FIXTURE, **out)
