"""NMPC closed-loop solve-time benchmark; same metrics schema and flags as `bench_mpc.py` (see `summarise`)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_mpc as b

if __name__ == "__main__":  # before numpy/casadi load
    _a = b._timing_args(sys.argv[1:])
    b.apply_timing_settings(_a.timing_settings, _a.threads)

from hybrid_av.config import load_dataclass, make_run_dir
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.vehicle.params import TyreParams, VehicleParams


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--scenario", choices=["straight", "circle"], default="circle")
    ap.add_argument("--backend", choices=["ipopt", "acados"], default="ipopt")
    ap.add_argument("--discard", type=int, default=50, help="warm-up ticks left out")
    b.add_timing_args(ap)
    a = ap.parse_args(argv)
    settings = b.apply_timing_settings(a.timing_settings, a.threads)
    cfg = load_dataclass(NMPCConfig, b.ROOT / "configs/mpc/nmpc.yaml")
    mpc = BicycleNMPC(VehicleParams(), TyreParams(), cfg, backend=a.backend)
    total, split = b.run_closed_loop(mpc, a.scenario, a.steps, cfg.N)
    m = {"scenario": a.scenario, "steps": a.steps} | b.summarise(f"nmpc_{a.backend}", total, split, a.discard)
    m = b.with_environment(m, settings, a)
    d = make_run_dir("bench_nmpc", {"nmpc": cfg})
    (d / "metrics.json").write_text(json.dumps(m, indent=2))
    if a.metrics_out:
        a.metrics_out.write_text(json.dumps(m, indent=2))
    print(
        f"{a.backend}: p50 {m['p50_ms']:.2f} ms  p99 {m['p99_ms']:.2f} ms  max {m['max_ms']:.2f} ms  "
        f"soft misses {m['soft_misses']}  hard misses {m['hard_misses']}  -> {d}/metrics.json"
    )


if __name__ == "__main__":
    main()
