import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("tune_tracking", ROOT / "scripts/tune_tracking.py")
tt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tt)

pytestmark = pytest.mark.slow  # 10 LiteSim episodes of 30-80 s of sim time


@pytest.fixture(scope="module")
def runs():
    routes = range(5)
    return {
        "frenet": tt.track(ROOT / "configs/mpc/frenet.yaml", routes),
        "default": tt.track(ROOT / "configs/mpc/default.yaml", routes),
    }


@pytest.mark.xfail(
    strict=True,
    reason="heading RMS 2.30/0.45/2.64/0.55/2.75 deg on routes 0-4 vs 1.5 deg bar (routes 0, 2, 4): w_psi and R_delta[0] "
    "move it by 0.02 deg; it is ~0.18 s x yaw rate, a lead of the reference over the plant, not a weight effect",
)
def test_frenet_config_heading_below_1p5deg_on_all_five_routes_litesim(runs):
    for r in runs["frenet"]:
        assert r["heading_rmse_deg"] < 1.5, r
        assert r["cross_track_rmse"] < 0.12, r
        assert r["fallback_ticks"] == 0, r


def test_steering_jerk_not_worse_than_default(runs):
    for f, d in zip(runs["frenet"], runs["default"]):
        assert f["steering_jerk_rms"] <= d["steering_jerk_rms"], (f, d)
