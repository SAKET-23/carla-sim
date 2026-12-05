import dataclasses
import json
import sys
from pathlib import Path

import pytest

from hybrid_av.eval import final_bench as fb
from hybrid_av.eval import seeds as seeds_mod
from hybrid_av.eval.final_bench import (
    Block,
    Cell,
    FinalRow,
    MatrixSpec,
    build_stack,
    load_matrix,
    plan_episodes,
)

SPEC = load_matrix(fb.DEFAULT_MATRIX)
A, B = Cell("A"), Cell("B")
sys.path.insert(0, "scripts")


def _row(cell, family, seed, backend="litesim"):
    return FinalRow(cell.config, cell.variant, family, seed, backend, "ground_truth", True, 0, 0, 1.0, 1.0, 1.0, 3.0, 5.0, False, "t")  # fmt: skip


def _small(start=50000, n=4):
    blk = Block((A, B), ("nominal", "wet_curve"), start, n)
    return MatrixSpec(SPEC.cells, SPEC.families, {"litesim": (blk,)}, SPEC.pairs, SPEC.switches)


class Counter:
    calls = 0

    def __call__(self, cell, family, seed):
        Counter.calls += 1
        return _row(cell, family, seed)


def double(cell, family, seed):  # module level: picklable for workers=2
    return dataclasses.replace(_row(cell, family, seed), driving_score=float(seed % 7))


def test_matrix_yaml_loads():
    assert len(SPEC.families) == 14
    assert (len(SPEC.pairs["carla"]), len(SPEC.pairs["litesim"])) == (10, 5)
    assert [c.label for c in SPEC.cells] == ["A", "B", "C", "D", "E", "F", "G/no_radar", "G/no_camera", "G/no_lidar", "H", "I", "F/gt_inputs", "H/gt_inputs", "I/gt_inputs"]  # fmt: skip


def test_plan_counts():
    assert len(plan_episodes(SPEC, "litesim")) == 4200
    carla = plan_episodes(SPEC, "carla")
    assert len(carla) == 1520
    assert sum(c == A for c, _, _ in carla) == 14 * 20


def test_plan_litesim_excludes_perception_cells():
    lite = {c.label for c, _, _ in plan_episodes(SPEC, "litesim")}
    assert not lite & set("DEFGHI") and not any(label.startswith("G") for label in lite)
    assert not any(c.variant == "gt_inputs" for c, _, _ in plan_episodes(SPEC, "carla"))


def test_gt_inputs_forces_ground_truth():
    f, g = SPEC.switches["F"], SPEC.switches["F/gt_inputs"]
    assert (g["objects"], g["localization"]) == ("ground_truth", "ground_truth")
    assert {k: v for k, v in g.items() if k not in ("objects", "localization")} == {
        k: v for k, v in f.items() if k not in ("objects", "localization")
    }
    from hybrid_av.vehicle.actuation import LongitudinalMap
    from hybrid_av.vehicle.params import VehicleParams

    assert build_stack(g, VehicleParams(), LongitudinalMap()).planner == "frenet"
    with pytest.raises(NotImplementedError):
        build_stack(f, VehicleParams(), LongitudinalMap())  # perception objects


def test_plan_all_seeds_heldout():
    assert all(s >= 100000 for b in ("litesim", "carla") for _, _, s in plan_episodes(SPEC, b))


def test_runner_is_resumable(tmp_path):
    spec, Counter.calls = _small(), 0
    fb.run_matrix(spec, "litesim", tmp_path, Counter(), final=False)
    assert Counter.calls == 16
    next((tmp_path / "episodes").rglob("*.json")).unlink()
    Counter.calls = 0
    rows = fb.run_matrix(spec, "litesim", tmp_path, Counter(), final=False)
    assert Counter.calls == 1 and len(rows) == 16


def test_runner_retries_once_then_marks_crashed(tmp_path):
    n = {"k": 0}

    def flaky(times):
        def fn(cell, family, seed):
            if (cell, family, seed) == (A, "nominal", 50000) and n["k"] < times:
                n["k"] += 1
                raise RuntimeError("boom")
            return _row(cell, family, seed)

        return fn

    rows = fb.run_matrix(_small(n=2), "litesim", tmp_path / "x", flaky(2), final=False)
    bad = [r for r in rows if r.crashed]
    assert len(bad) == 1 and not bad[0].success and len(rows) == 8
    n["k"] = 0
    rows = fb.run_matrix(_small(n=2), "litesim", tmp_path / "y", flaky(1), final=False)
    assert not any(r.crashed for r in rows)


def test_runner_final_flag_calls_guard(tmp_path):
    with pytest.raises(
        seeds_mod.HeldoutSeedError if hasattr(seeds_mod, "HeldoutSeedError") else fb.HeldoutSeedError
    ):
        fb.run_matrix(_small(), "litesim", tmp_path, Counter(), final=True)


def test_guard_hook_is_called_when_present(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(seeds_mod, "guard_seeds", lambda s, **kw: seen.update(kw), raising=False)
    fb.run_matrix(_small(100000, 1), "litesim", tmp_path, Counter(), final=True)
    assert seen == {"heldout_ok": True, "final": True, "purpose": "x8 litesim"}


def test_fallback_refuses_heldout_without_hook(tmp_path, monkeypatch):
    monkeypatch.delattr(seeds_mod, "guard_seeds", raising=False)
    with pytest.raises(fb.HeldoutSeedError):
        fb.run_matrix(_small(100000, 1), "litesim", tmp_path, Counter(), final=False)
    with pytest.raises(fb.HeldoutSeedError):
        fb.refuse_heldout([100049])
    fb.refuse_heldout([50000, 60000])  # development and validation seeds pass


def test_litesim_episode_neutral_policy():
    row = fb.litesim_episode(A, "nominal", 50000)  # a development seed: no held-out run in tests
    assert (row.backend, row.obs_mode, row.config) == ("litesim", "ground_truth", "A")
    assert not row.crashed and 0.0 <= row.route_completion <= 1.0


def test_matrix_deterministic_across_workers(tmp_path):
    spec = _small(n=3)
    r1 = fb.run_matrix(spec, "litesim", tmp_path / "w1", double, 1, final=False)
    r2 = fb.run_matrix(spec, "litesim", tmp_path / "w2", double, 2, final=False)
    assert r1 == r2


def test_cli_smoke_overrides_refuse_heldout(tmp_path):
    import run_final_bench as cli

    base = ["--backend", "litesim", "--out", str(tmp_path)]
    for extra in (["--cells", "A", "--seeds", "100000,2"], ["--final", "--cells", "A"]):
        with pytest.raises(SystemExit) as e:
            cli.main([*base, *extra])
        assert e.value.code != 0
    cli.main([*base, "--cells", "A", "--families", "nominal", "--seeds", "50000,1"])
    assert json.loads(next(Path(tmp_path).rglob("50000.json")).read_text())["config"] == "A"
