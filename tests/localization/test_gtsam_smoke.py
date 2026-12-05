import numpy as np
import pytest

gtsam = pytest.importorskip("gtsam", reason="gtsam not installed (slam extra)")


def test_gtsam_version_is_4_2():
    from importlib.metadata import version

    assert version("gtsam") == "4.2"


def test_customfactor_available():
    k = gtsam.symbol("x", 0)
    f = gtsam.CustomFactor(
        gtsam.noiseModel.Isotropic.Sigma(1, 1.0), [k], lambda _f, v, H: np.array([v.atVector(k)[0] - 2.0])
    )
    v = gtsam.Values()
    v.insert(k, np.array([5.0]))
    assert abs(f.error(v) - 0.5 * 9.0) < 1e-9


def test_fixed_lag_smoother_available():
    # 4.2 keeps it in gtsam_unstable (A10 imports from there). A disconnected variable segfaults when
    # marginalised, so the keys are chained with between factors.
    from gtsam_unstable import FixedLagSmootherKeyTimestampMap, IncrementalFixedLagSmoother

    sm = IncrementalFixedLagSmoother(5.0)
    X = gtsam.symbol_shorthand.X
    nm = gtsam.noiseModel.Isotropic.Sigma(3, 1.0)
    for i, t in enumerate([0.0, 2.0, 4.0, 6.0]):
        g, v, ts = gtsam.NonlinearFactorGraph(), gtsam.Values(), FixedLagSmootherKeyTimestampMap()
        if i == 0:
            g.add(gtsam.PriorFactorPose2(X(0), gtsam.Pose2(), nm))
        else:
            g.add(gtsam.BetweenFactorPose2(X(i - 1), X(i), gtsam.Pose2(1, 0, 0), nm))
        v.insert(X(i), gtsam.Pose2(i, 0, 0))
        ts.insert((X(i), t))
        sm.update(g, v, ts)
    est = sm.calculateEstimate()
    assert not est.exists(X(0)) and est.exists(X(3))


def test_combined_imu_factor_available():
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(9.81)
    m = gtsam.PreintegratedCombinedMeasurements(p, gtsam.imuBias.ConstantBias())
    for _ in range(20):
        m.integrateMeasurement(np.array([0.0, 0.0, 9.81]), np.array([0.0, 0.0, 0.2]), 0.05)
    assert abs(m.deltaTij() - 1.0) < 1e-9
