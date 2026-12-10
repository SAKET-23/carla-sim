"""The C linearize_horizon reproduces the Python one: A, B, c, the QP (P, q, A, l, u) built from them, and closed-loop controls."""

import subprocess

import numpy as np
import pytest

import hybrid_av.mpc.controller as ctl
from hybrid_av.mpc import native
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ExpertPolicy
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def _built() -> bool:
    try:
        native.build()  # tests may compile; the control loop never does (see test_load_never_compiles)
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        return False
    return native.load() is not None


def test_load_never_compiles(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "_LIB", tmp_path / "missing.so")
    monkeypatch.setattr(native, "_fn", False)
    monkeypatch.setattr(native, "build", lambda: pytest.fail("load() must not compile"))
    assert native.load() is None


needs_lib = pytest.mark.skipif(not _built(), reason="no C compiler")
CASES = (("nominal", 50000), ("wet_curve", 50001), ("cross_red", 50002), ("stopped_vehicle", 50003))


def _episode(family, seed, ticks, compiled, spy=None):
    params, lm = VehicleParams(), LongitudinalMap()
    sim = LiteSim(params, lm)
    st = AutonomyStack(params, lm, MPCConfig(compiled_assembly=compiled), ReferenceConfig())
    obs = sim.reset(make_scenario(family, seed))
    st.reset(sim.route())
    src, cmds = ExpertPolicy(), []
    for k in range(ticks):
        f = st.features(obs)
        if k % 2 == 0:
            a = src(f.z, f)
        out = st.act(obs, a, f)
        cmds.append([out.command.steer, out.command.throttle, out.command.brake])
        obs, _ = sim.step(out.command)
    return np.array(cmds)


@needs_lib
@pytest.mark.parametrize("family,seed", CASES)
def test_matrices_match_on_recorded_steps(family, seed, monkeypatch):
    rec = []
    py_lin, py_build = ctl.linearize_horizon, ctl.QPBuilder.build

    def lin(x, u, p, dt):
        out = py_lin(x, u, p, dt)
        rec.append([(x.copy(), u.copy(), p, dt, out)])
        return out

    def build(self, A, B, c, *rest):
        rec[-1].append((self, (A, B, c, *rest)))
        return py_build(self, A, B, c, *rest)

    monkeypatch.setattr(ctl, "linearize_horizon", lin)
    monkeypatch.setattr(ctl.QPBuilder, "build", build)
    _episode(family, seed, 120, compiled=False)
    assert len(rec) > 50
    for (x, u, p, dt, (A, B, c)), (qb, args) in (r for r in rec if len(r) == 2):
        An, Bn, cn = native.linearize_horizon(x, u, p, dt)
        for want, got in ((A, An), (B, Bn), (c, cn)):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
        want = py_build(qb, A, B, c, *args[3:])
        got = py_build(qb, An, Bn, cn, *args[3:])
        for w, g in zip(want, got):
            if hasattr(w, "indptr"):  # same sparsity pattern, so OSQP's update path stays valid
                assert (w.indptr == g.indptr).all() and (w.indices == g.indices).all()
                w, g = w.data, g.data
            both_inf = np.isinf(w) & np.isinf(g)
            np.testing.assert_allclose(np.where(both_inf, 0, g), np.where(both_inf, 0, w), rtol=0, atol=1e-9)


@needs_lib
@pytest.mark.parametrize("family,seed", CASES)
def test_closed_loop_controls_match(family, seed):
    py, c = _episode(family, seed, 300, False), _episode(family, seed, 300, True)
    np.testing.assert_allclose(c, py, rtol=0, atol=1e-9)
