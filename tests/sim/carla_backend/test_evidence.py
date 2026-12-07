import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.sim.carla_backend.evidence import (
    estimate_bytes_per_tick,
    extract,
    write_evidence_rig,
)
from hybrid_av.sim.carla_backend.sensors import SensorSpec, load_rig
from hybrid_av.viz.evidence.pack import Pack

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "configs/sensors/carla_rig_v2.yaml"


class Datum:
    def __init__(self, raw: np.ndarray, **kw):
        self.raw_data, self.frame = raw.tobytes(), 1
        self.__dict__.update(kw)


def _spec(i, bp, **attrs):
    return SensorSpec(i, bp, {k: str(v) for k, v in attrs.items()}, 1.0, 0.5, 2.0, 0.0)


def test_write_evidence_rig_groups_views_and_ignores_enabled(tmp_path):
    p = write_evidence_rig(V2, {"base", "surround"}, ["chase"], tmp_path / "rig.yaml")
    ids = {
        s.id for s in load_rig(p)
    }  # no `enabled` key survives, so load_rig keeps the disabled surround cameras
    assert {"lidar", "radar_front", "radar_rear", "cam_F", "sem_RR", "chase"} <= ids
    assert "imu" not in ids and "camera_front_right" not in ids
    assert yaml.safe_load(p.read_text())["sensors"][-1]["id"] == "chase"


def test_extract_converts_to_base_frame():
    specs = [
        _spec("lidar", "sensor.lidar.ray_cast"),
        _spec("radar_a", "sensor.other.radar"),
        _spec("cam", "sensor.camera.rgb"),
        _spec("sem", "sensor.camera.semantic_segmentation"),
    ]
    bgra = np.zeros((2, 4, 4), np.uint8)
    bgra[..., 2], bgra[..., 0] = 7, 200  # R = class id 7
    data = {
        "lidar": Datum(np.array([[3, 2, 0.5, 0.9]], np.float32)),
        "radar_a": Datum(
            np.array([[-4.0, 0.2, 0.0, 30.0]], np.float32)
        ),  # velocity, azimuth, altitude, depth
        "cam": Datum(bgra, width=4, height=2),
        "sem": Datum(bgra, width=4, height=2),
        "gone": None,
    }
    arrays, images = extract(data, specs, full=True)
    assert np.allclose(arrays["lidar"], [[4.0, -1.5, 2.5, 0.9]])  # y flipped, mount (1, 0.5, 2) added
    assert np.allclose(arrays["radar"], [[30.0, -0.2, 0.0, -4.0, 0]])
    assert images["cam"].size == (4, 2) and images["sem"].shape == (2, 4) and (images["sem"] == 7).all()
    arrays, images = extract(data, specs, full=False)
    assert set(arrays) == {"radar"} and not images


def test_estimate_scales_with_record_every_and_surround():
    base = load_rig(V2, groups={"base"})
    surround = load_rig(V2, groups={"base", "surround"})
    a, b = estimate_bytes_per_tick(base, 2, 0.05), estimate_bytes_per_tick(surround, 2, 0.05)
    assert 1e5 < a < 5e6 and b > 2 * a
    assert estimate_bytes_per_tick(base, 4, 0.05) < a


def test_carla_backend_evidence_pack_with_fake(fake_carla, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_scenario_ev2", ROOT / "scripts/run_scenario.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    routes = tmp_path / "routes.yaml"
    routes.write_text(
        yaml.safe_dump({"nominal": {"town": "Town03_Opt", "start": [0, 0, 0, 0], "goal": [200, 0, 0]}})
    )
    monkeypatch.setattr(mod, "ROUTES", routes)
    ev = tmp_path / "ev"
    argv = [
        "run_scenario.py",
        "--backend",
        "carla",
        "--town",
        "Town03_Opt",
        "--ticks",
        "6",
        "--rig-groups",
        "base,surround",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--evidence", str(ev), "--out", str(tmp_path / "out")])
    mod.main()
    m = json.loads((ev / "manifest.json").read_text())
    p = Pack(ev)
    assert (
        m["backend"] == "carla" and m["rig_groups"] == ["base", "surround"] and m["carla_version"] == "0.9.16"
    )
    assert {"ego", "cameras", "lidar", "radar", "actors", "mpc"} <= set(m["streams"])
    assert {"cam_F", "sem_RR", "chase", "camera_front"} <= set(m["cameras"])
    assert p.image("raw", "cam_F", 0).size == (4, 2) and p.get("lidar", 0) is not None
