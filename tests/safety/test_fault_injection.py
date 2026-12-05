import importlib.util
import json
from pathlib import Path

import pytest

from hybrid_av.config import load_dataclass
from hybrid_av.safety.fallback import FallbackConfig

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "run_fault_injection", ROOT / "scripts" / "run_fault_injection.py"
)
rfi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rfi)


def test_single_injection_stops_in_lane():
    e = rfi.run_episode("exception", 60)
    assert e["stop_in_lane"] and e["max_level"] == 3


@pytest.mark.slow
def test_fault_matrix_stops_in_lane():
    pytest.importorskip("casadi")  # the nmpc extra
    out = rfi.run_f302(n=20)
    assert set(out) == {f"{c}/{k}" for c in ("ltv", "nmpc") for k in rfi.KINDS}
    for name, r in out.items():
        assert r["stop_in_lane"] == r["n"] == 20 and r["collisions"] == 0, (name, r)


@pytest.mark.slow
def test_stanley_vs_pure_pursuit_report():
    r = rfi.run_f301()
    (ROOT / "results/control/f301_l2.json").write_text(json.dumps(r, indent=1) + "\n")
    cfg = load_dataclass(FallbackConfig, ROOT / "configs/safety/fallback.yaml")
    best = r[cfg.l2 + ("_cap" if cfg.l2_v_cap < 1e8 else "")]  # the shipped L2
    assert best["max_cross_track_m"] < 1.0 and best["lane_departures"] == 0, best
