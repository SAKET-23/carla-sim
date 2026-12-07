"""Host-runnable core of stereo_node and thermal_node (no rclpy)."""

from pathlib import Path

import numpy as np
from hybrid_av_nodes.sensor_core import STEREO_SIZE, stereo_cloud, thermal_frame

from hybrid_av.config import load_dataclass
from hybrid_av.sensors.thermal import ThermalConfig

ROOT = Path(__file__).resolve().parents[4]
CFG = load_dataclass(ThermalConfig, ROOT / "configs" / "sensors" / "thermal.yaml")


def test_stereo_cloud_depth_from_synthetic_pair():
    from hybrid_av.sensors.stereo import synth_pair

    depth = np.full(STEREO_SIZE[::-1], 21.6)
    left, right = synth_pair(depth, 480.0, 0.54, np.random.default_rng(0))
    d, pts = stereo_cloud(left, right, 480.0, 0.54, 60.0)
    assert abs(np.nanmedian(d) - 21.6) < 0.5 and len(pts)


def test_stereo_cloud_blank_pair_is_empty_not_error():
    g = np.full((*STEREO_SIZE[::-1], 3), 128, np.uint8)
    d, pts = stereo_cloud(g, g, 480.0, 0.54, 60.0)
    assert pts.shape == (0, 3) and np.isnan(d).mean() > 0.8


def test_thermal_frame_640x360_from_1280x720_instance():
    inst = np.zeros((720, 1280, 4), np.uint8)
    inst[..., 2] = 7  # CARLA tag 7 = road
    out = thermal_frame(inst, {}, 45.0, 0.0, CFG, np.random.default_rng(0))
    assert out.shape == (360, 640) and out.dtype == np.uint16
