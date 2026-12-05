import json
from pathlib import Path

import numpy as np
import osqp

from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import circle_reference, closed_loop

SPIKES = Path(__file__).resolve().parents[2] / "results/control/spikes.json"
N_CALLS = 500


def _capture_qps(n):
    """The QPs OSQP sees on n consecutive ticks of a circle (the values change every tick)."""
    mpc, qps = BicycleMPC(VehicleParams(), MPCConfig()), []
    solve = mpc._solve_qp
    mpc._solve_qp = lambda Pm, q, A, l, u, *a: (qps.append((Pm, q, A, l, u)), solve(Pm, q, A, l, u, *a))[1]
    closed_loop(mpc, lambda e: circle_reference(e, 40.0, 10.0), np.array([10.0, 0, 0, 0, 0, 0]), n)
    return qps


def _update_times(prob, ax_seq):
    t = []
    for ax in ax_seq:
        prob.update(Ax=ax)
        info = prob.solve(raise_error=False).info
        assert np.isfinite(info.update_time) and np.isfinite(info.solve_time)
        t.append(info.update_time)
    return np.array(t)


def test_spike_osqp_update_refactorises():
    qps = _capture_qps(60)
    Pm, q, A, l, u = qps[0]
    prob = osqp.OSQP()
    prob.setup(Pm, q, A, l, u, eps_abs=1e-3, eps_rel=1e-3, max_iter=50, polishing=False, verbose=False)
    ax = [qp[2].data for qp in qps]
    same = _update_times(prob, [ax[0]] * N_CALLS)
    changed = _update_times(prob, [ax[i % len(ax)] for i in range(N_CALLS)])
    ratio = float(np.median(changed) / np.median(same))
    verdict = "refactorises" if ratio >= 3.0 else "reuses"
    spikes = json.loads(SPIKES.read_text()) if SPIKES.exists() else {}
    spikes["osqp_update"] = verdict
    spikes["osqp_update_detail"] = {
        "unchanged_median_us": float(np.median(same) * 1e6),
        "changed_median_us": float(np.median(changed) * 1e6),
        "ratio": ratio,
        "n_calls": N_CALLS,
        "osqp": osqp.__version__,
    }
    SPIKES.write_text(json.dumps(spikes, indent=2) + "\n")
