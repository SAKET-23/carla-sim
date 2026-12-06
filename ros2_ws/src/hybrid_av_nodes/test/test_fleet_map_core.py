"""fleet_map_node core: scans from several vehicles into one map-frame FleetMap; delay and loss; no rclpy."""

import numpy as np
import pytest
from hybrid_av_nodes.fleet_map_core import FleetMapCore, lidar_to_map

MOUNT_Z = 1.9


def _wall_scan(n=40):
    """Lidar-frame cloud of a wall 8 m ahead (x forward), 1 m tall, sensor 1.9 m above the ground."""
    wy, wz = np.meshgrid(np.linspace(-3, 3, n), np.linspace(-1.6, -0.9, 5))
    return np.c_[np.full(wy.size, 8.0), wy.ravel(), wz.ravel(), np.ones(wy.size)].astype(np.float32)


def test_lidar_to_map_applies_yaw_and_mount():
    p, o = lidar_to_map(np.array([[1.0, 0.0, -1.9, 0.5]], np.float32), (10.0, 20.0, np.pi / 2), MOUNT_Z)
    assert p == pytest.approx(np.array([[10.0, 21.0, 0.0]]), abs=1e-6)
    assert o == pytest.approx([10.0, 20.0, MOUNT_Z])


def test_two_vehicles_fill_one_map():
    core = FleetMapCore()
    assert core.cloud().shape == (0, 3)
    core.scan(0, _wall_scan(), (0.0, 0.0, 0.0), 1.0, 1.0)
    one = len(core.cloud())
    core.scan(1, _wall_scan(), (0.0, 30.0, 0.0), 1.0, 1.0)
    pts = core.cloud()
    assert one > 0 and len(pts) > one
    assert pts[:, 1].max() > 25.0 and pts[:, 1].min() < 5.0  # wall seen from y = 0 and from y = 30


def test_delay_and_loss_params_applied():
    late = FleetMapCore(delay_s=0.2)
    late.scan(0, _wall_scan(), (0.0, 0.0, 0.0), stamp=1.0, now=1.5)
    assert late.map.n_dropped_late == 1 and len(late.cloud()) == 0
    late.scan(0, _wall_scan(), (0.0, 0.0, 0.0), stamp=1.0, now=1.1)
    assert len(late.cloud()) > 0
    lossy = FleetMapCore(loss=1.0)
    lossy.scan(0, _wall_scan(), (0.0, 0.0, 0.0), 1.0, 1.0)
    assert lossy.map.n_dropped_loss == 1 and len(lossy.cloud()) == 0
