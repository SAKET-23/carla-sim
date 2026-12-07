import importlib.util
from pathlib import Path

import numpy as np

from hybrid_av.eval.recorder import VIEWS

_S = Path(__file__).resolve().parents[2] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("eval_wetness", _S / "eval_wetness.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_front_view_matches_rig_mount():
    import yaml

    rig = yaml.safe_load((_S.parent / "configs/sensors/carla_rig.yaml").read_text())["sensors"]
    m = next(s["mount"] for s in rig if s["id"] == "camera_front")
    assert VIEWS["front"] == {"x": m["x"], "z": m["z"], "pitch": m.get("pitch", 0.0)}


def test_eval_wetness_warning_metric_on_synthetic_series():
    ew = _load()
    t = np.arange(0, 20, 0.1)
    cue = (t >= 2.0).astype(float)
    mu = np.where(t >= 9.0, 0.6, 1.0)
    assert abs(ew.warning_metrics(t, cue, mu)["warning_s"] - 7.0) < 1e-9
    dry = ew.warning_metrics(t, np.zeros_like(t), np.ones_like(t))
    assert dry["false_alarm_frac"] == 0 and np.isnan(dry["warning_s"])
