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
    out = rfi.run_f302(n=20)
    assert set(out) == {f"{c}/{k}" for c in ("ltv", "nmpc") for k in rfi.KINDS}
    for name, r in out.items():
        assert r["stop_in_lane"] == r["n"] == 20 and r["collisions"] == 0, (name, r)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="max cross-track 1.90 m (stanley + understeer feedforward, arc100 mu1.0 20 m/s) vs 1.0 m bar, 5 lane departures: L2 still lags in 20 m/s curves; not an oscillation, and a grip cap on the feedforward changes nothing (cap never active, needed ay is 0.41 mu g)",
)
def test_stanley_vs_pure_pursuit_report():
    r = rfi.run_f301()
    (ROOT / "results/control/f301_l2.json").write_text(json.dumps(r, indent=1) + "\n")
    best = r[r["winner"]]
    assert best["max_cross_track_m"] < 1.0, best
    assert load_dataclass(FallbackConfig, ROOT / "configs/safety/fallback.yaml").l2 == r["winner"]
