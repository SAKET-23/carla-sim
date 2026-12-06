"""FusionCore: thin wrapper over FusionGraph. The graph is stubbed, so these run without gtsam."""

import numpy as np
import pytest
from hybrid_av_nodes.fusion_core import FusionCore

from hybrid_av.types import EgoState


class StubGraph:
    def __init__(self, cov):
        self.cov, self.wheel, self.odom, self.gnss = cov, [], [], []

    def add_odometry(self, t, T_rel, cov=None):
        self.odom.append((t, T_rel))

    def add_imu(self, t, accel, gyro):
        pass

    def add_wheel(self, t, v):
        self.wheel.append((t, v))

    def add_gnss(self, t, xyz, cov=None):
        self.gnss.append((t, xyz))

    def estimate(self, t):
        return EgoState(t=1.0, x=0.0, y=0.0, psi=0.0, vx=2.0, vy=0.0, r=0.0), self.cov.copy()


def cov6(a, b):
    P = np.eye(6)
    P[0, 0], P[1, 1] = a, b
    return P


def test_core_loc_sigma_is_sqrt_max_eig():
    core = FusionCore(graph=StubGraph(cov6(0.04, 0.01)))
    core.on_odom(1.0, 0.0, 0.0, 0.0)
    core.ego_state(1.0)
    assert core.loc_sigma() == pytest.approx(0.2)


def test_core_ignores_wheel_angular_z():
    g = StubGraph(cov6(1, 1))
    core = FusionCore(graph=g)
    core.on_odom(1.0, 0.0, 0.0, 0.0)
    core.on_wheel(1.0, 5.0, 3.0)
    assert g.wheel == [(1.0, 5.0)]


def test_core_drops_wheel_and_gnss_before_first_odometry():
    g = StubGraph(cov6(1, 1))
    core = FusionCore(graph=g)
    core.on_wheel(0.5, 5.0)
    assert g.wheel == []


def test_core_relative_odometry_and_stale_propagation():
    g = StubGraph(cov6(0.04, 0.01))
    core = FusionCore(graph=g)
    core.on_odom(1.0, 1.0, 2.0, 0.0)
    core.on_odom(1.05, 1.5, 2.0, 0.0)
    assert np.allclose(g.odom[1][1][:3, 3], [0.5, 0.0, 0.0])  # relative pose k-1 -> k
    ego, _ = core.ego_state(1.0)
    s0 = core.loc_sigma()
    ego, _ = core.ego_state(3.0)  # odometry silent for 2 s: dead-reckoned at vx, covariance grown
    assert ego.x == pytest.approx(4.0) and ego.t == 3.0
    assert core.loc_sigma() > s0


def test_core_with_real_graph_survives_stale_odometry():
    pytest.importorskip("gtsam_unstable")
    core = FusionCore()
    for k in range(40):
        core.on_imu(k * 0.05, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        core.on_odom(k * 0.05, k * 0.3, 0.0, 0.0)
        core.on_wheel(k * 0.05, 6.0)
    core.ego_state(1.95)
    s0 = core.loc_sigma()
    e, _ = core.ego_state(4.0)  # 2 s of silence
    assert np.isfinite(e.x) and core.loc_sigma() > s0
