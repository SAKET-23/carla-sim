import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "tune_tracking", Path(__file__).resolve().parents[2] / "scripts/tune_tracking.py"
)
tt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tt)


def test_tune_tracking_outputs_all_fields(tmp_path):
    out = tmp_path / "t.json"
    tt.main(["--config", "configs/mpc/frenet.yaml", "--routes", "0", "--time-limit", "12", "--out", str(out)])
    r = json.loads(out.read_text())
    assert {"config", "routes"} <= set(r)
    assert {
        "route",
        "heading_rmse_deg",
        "cross_track_rmse",
        "steering_jerk_rms",
        "fallback_ticks",
        "course_error_deg",
    } <= set(r["routes"][0])
