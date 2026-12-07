from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from hybrid_av.weightspace import validate
from hybrid_av.weightspace.editors.anthropic_editor import _default_rollout_fn
from hybrid_av.weightspace.loop import b_edit
from hybrid_av.weightspace.schema import WeightSpaceConfig
from tests.weightspace.test_bundle import fake_result

CFG = replace(WeightSpaceConfig(), backend="carla", servers=(2000, 3000))


class _Fake(list):
    """The recorded (family, seed, port) calls; `fail_ood` makes every OOD episode fail."""

    fail_ood = False


@pytest.fixture
def fake_carla(monkeypatch):
    """Replaces the per-port CARLA episode of the benchmark; threads stand in for the per-server processes."""
    calls = _Fake()

    def episode(source, family, seed, overrides, port):
        calls.append((family, seed, port))
        r = fake_result(seed, 10, family, fail_at=5 if family != "nominal" and calls.fail_ood else None)
        r.driving_score, r.route_completion, r.infractions = float(seed % 100), 1.0, {"off_road_m": 0}
        return r, 2500.0

    monkeypatch.setattr("hybrid_av.eval.benchmark._episode", episode)
    monkeypatch.setattr(validate, "ProcessPoolExecutor", ThreadPoolExecutor)
    return calls


def test_make_eval_fn_carla_spreads_over_servers(fake_carla, zero_policy):
    s = validate.make_eval_fn("wet_curve", CFG, validate.default_stack_factory)(zero_policy)
    assert len(fake_carla) == 90 and {p for *_, p in fake_carla} == {2000, 3000}
    assert list(s.nominal_scores) == [float(x % 100) for x in range(50000, 50050)]
    assert s.env_steps == 900


def test_carla_eval_matches_litesim_interface(fake_carla, zero_policy):
    f = validate.make_eval_fn("wet_curve", CFG, validate.default_stack_factory)
    s = f(zero_policy)
    assert isinstance(s, validate.EvalSummary) and s.ood_success_rate == 1.0
    assert f(zero_policy) is s and len(fake_carla) == 90


def test_short_circuit_skips_retention_after_ood_failure(fake_carla, zero_policy, tiny_policy):
    fake_carla.fail_ood = True
    cfg = replace(CFG, gate_short_circuit=True)
    f = validate.make_eval_fn("wet_curve", cfg, validate.default_stack_factory)
    g = validate.behavioural_gates(tiny_policy, zero_policy, f, cfg)
    assert [x.gate for x in g] == ["ood_success"] and not g[0].passed
    assert not any(fam == "nominal" for fam, *_ in fake_carla)


def test_b_edit_is_policy_steps():
    assert b_edit({"env_steps": {"gates": 252463, "rollouts": 0}}) == 126231


def test_run_rollout_tool_uses_carla_backend(fake_carla, zero_policy):
    r = _default_rollout_fn(CFG)(zero_policy, "nominal", 3)
    assert r["steps"] == 10 and fake_carla == [("nominal", 3, 2000)]
