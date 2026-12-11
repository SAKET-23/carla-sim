import numpy as np
import pytest
import yaml

from hybrid_av.eval.benchmark import _bootstrap_ci, run_benchmark
from hybrid_av.eval.metrics import ood_failed
from hybrid_av.eval.runner import EpisodeResult
from hybrid_av.scenarios import make_scenario

KEYS = (
    "collision_pedestrian",
    "collision_vehicle",
    "collision_static",
    "red_light",
    "stop_sign",
    "off_road_m",
    "timeout",
    "blocked",
)


def _result(**kw):
    d = {
        "scenario": "x", "seed": 0, "route_completion": 1.0, "infractions": {k: 0 for k in KEYS},
        "driving_score": 100.0, "cross_track_rmse": 0.0, "heading_rmse_deg": 0.0, "steering_jerk_rms": 0.0,
        "mpc_solve_ms_p50": 1.0, "mpc_solve_ms_p99": 1.0, "mpc_fallbacks": 0, "mpc_hold_ticks": 0, "slack_friction_steps": 0,
        "max_lat_accel_ratio": 0.5, "min_ttc": 10.0, "deadlock": False, "duration": 10.0, "trace": {},
    }  # fmt: skip
    d.update(kw)
    return EpisodeResult(**d)


def test_ood_failed_rules():
    assert ood_failed(_result(max_lat_accel_ratio=1.1), "wet_curve")
    assert ood_failed(_result(slack_friction_steps=11), "wet_curve")
    assert not ood_failed(_result(max_lat_accel_ratio=0.9, slack_friction_steps=10), "wet_curve")
    assert ood_failed(_result(deadlock=True), "merge_deadlock") and not ood_failed(
        _result(), "merge_deadlock"
    )
    assert ood_failed(_result(infractions={**{k: 0 for k in KEYS}, "off_road_m": 3}), "wet_curve")


def test_ood_failed_wet_curve_incomplete_route():
    assert ood_failed(_result(route_completion=0.6), "wet_curve")
    assert not ood_failed(_result(route_completion=1.0), "wet_curve")


def test_ood_failed_nominal_and_collision():
    assert not ood_failed(_result(), "nominal")
    assert ood_failed(_result(route_completion=0.9), "nominal")
    assert ood_failed(_result(infractions={**{k: 0 for k in KEYS}, "red_light": 1}), "nominal")
    assert ood_failed(_result(infractions={**{k: 0 for k in KEYS}, "collision_vehicle": 1}), "wet_curve")
    assert ood_failed(_result(route_completion=0.5), "merge_deadlock")


def test_bootstrap_ci_deterministic():
    x = np.arange(10.0)
    lo, hi = _bootstrap_ci(x)
    assert (lo, hi) == _bootstrap_ci(x) and lo < x.mean() < hi
    assert _bootstrap_ci(np.ones(5)) == (1.0, 1.0)


def test_benchmark_small(tmp_path):
    cfg = tmp_path / "b.yaml"
    cfg.write_text("backend: litesim\nmethods:\n  - {name: mpc_only, source: constant}\n"
                   "scenarios:\n  - {family: nominal, seeds: [50000, 2], overrides: {traffic: false}}\n")  # fmt: skip
    rep = run_benchmark(cfg, tmp_path / "out", workers=1)
    assert len(rep.rows) == 2 and rep.summary["mpc_only"]["nominal"]["route_completion"]["mean"] == 1.0
    assert {"rows.csv", "summary.json", "report.md"} <= {p.name for p in (tmp_path / "out").iterdir()}


class _FakeCarla:
    """Stands in for CarlaSim and run_episode: records ports and routes, fails the seeds in `fail`."""

    def __init__(self):
        self.ports_used, self.seeds_used, self.attempts, self.routes, self.fail = [], [], {}, {}, {}

    def install(self, monkeypatch):
        import hybrid_av.eval.benchmark as bm
        import hybrid_av.sim.carla_backend.sim as sim_mod

        fake = self

        class Sim:
            def __init__(self, cfg):
                self.port = cfg.port
                fake.seeds_used.append(cfg.seed)
                fake.ports_used.append(cfg.port)

            def route(self):
                return type("R", (), {"length": 2500.0})()

            def close(self):
                pass

        def run_episode(sim, sc, stack, source):
            fake.attempts[sc.seed] = fake.attempts.get(sc.seed, 0) + 1
            fake.routes[sc.seed] = sc.carla_route
            if fake.attempts[sc.seed] <= fake.fail.get(sc.seed, 0):
                raise RuntimeError("server died")
            return _result(seed=sc.seed, trace={"z": np.zeros((4, 20), np.float32)})

        monkeypatch.setattr(sim_mod, "CarlaSim", Sim)
        monkeypatch.setattr(bm, "run_episode", run_episode)


@pytest.fixture
def fake_carla_bench(monkeypatch):
    f = _FakeCarla()
    f.install(monkeypatch)
    return f


def _cfg(tmp_path, servers=(2000,), seeds=(9900, 4), overrides="{}", extra=""):
    p = tmp_path / "b.yaml"
    p.write_text(
        f"backend: carla\nservers: {list(servers)}\n{extra}methods:\n  - {{name: base_policy, source: constant}}\n"
        f"scenarios:\n  - {{family: nominal, seeds: {list(seeds)}, overrides: {overrides}}}\n"
    )
    return p


def test_carla_bench_round_robins_servers(fake_carla_bench, tmp_path):
    run_benchmark(_cfg(tmp_path, servers=(2000, 3000)), tmp_path / "o", workers=1)
    assert fake_carla_bench.ports_used == [2000, 3000, 2000, 3000]
    assert fake_carla_bench.seeds_used == [9900, 9901, 9902, 9903]


def test_crashed_episode_retried_once_then_excluded(fake_carla_bench, tmp_path):
    fake_carla_bench.fail = {9901: 2}
    rep = run_benchmark(_cfg(tmp_path, seeds=(9900, 3)), tmp_path / "o", workers=1)
    cell = rep.summary["base_policy"]["nominal"]
    assert sum(r["crashed"] for r in rep.rows) == 1 and cell["n"] == 2 and cell["crashed"] == 1
    assert fake_carla_bench.attempts[9901] == 2


def test_crash_that_succeeds_on_retry_is_not_crashed(fake_carla_bench, tmp_path):
    fake_carla_bench.fail = {9901: 1}
    rep = run_benchmark(_cfg(tmp_path, seeds=(9900, 3)), tmp_path / "o", workers=1)
    assert sum(r["crashed"] for r in rep.rows) == 0 and fake_carla_bench.attempts[9901] == 2


def test_new_columns_present_and_saturation_counted(fake_carla_bench, tmp_path):
    rep = run_benchmark(_cfg(tmp_path, seeds=(9900, 1)), tmp_path / "o", workers=1)
    r = rep.rows[0]
    assert r["km"] == 2.5 and r["sat_target_curvature"] == 0.0 and r["cross_track_rmse"] == 0.0
    assert r["off_road"] == 0.0


def test_litesim_rows_unchanged_by_new_columns(tmp_path):
    cfg = tmp_path / "b.yaml"
    cfg.write_text("backend: litesim\nmethods:\n  - {name: mpc_only, source: constant}\n"
                   "scenarios:\n  - {family: nominal, seeds: [50000, 4], overrides: {traffic: false}}\n")  # fmt: skip
    rows = run_benchmark(cfg, tmp_path / "out", workers=1).rows
    assert [r["route_completion"] for r in rows] == [1.0] * 4 and all(r["crashed"] == 0 for r in rows)
    assert all(r["driving_score"] > 0 for r in rows)


def test_overrides_route_index_reaches_the_scenario(fake_carla_bench, tmp_path):
    run_benchmark(_cfg(tmp_path, seeds=(9900, 1), overrides="{route_index: 7}"), tmp_path / "o", workers=1)
    import hybrid_av.eval.benchmark as bm
    from hybrid_av.sim.carla_backend.routes import carla_scenario

    want = carla_scenario(make_scenario("nominal", 9900), "nominal", 9900, None,
                          bm._ROOT / "configs/scenarios/carla_routes.yaml", True, None, 7).carla_route  # fmt: skip
    assert fake_carla_bench.routes[9900] == want


def test_carla_without_servers_raises(tmp_path):
    cfg = tmp_path / "b.yaml"
    cfg.write_text("backend: carla\nmethods: []\nscenarios: []\n")
    with pytest.raises(ValueError):
        run_benchmark(cfg, tmp_path / "out")


def test_restart_cmd_runs_between_methods(fake_carla_bench, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **kw: calls.append(cmd))
    p = tmp_path / "b.yaml"
    p.write_text("backend: carla\nservers: [2000, 3000]\nrestart_cmd: 'r {port}'\nmethods:\n"
                 "  - {name: a, source: constant}\n  - {name: b, source: constant}\n"
                 "scenarios:\n  - {family: nominal, seeds: [9900, 1]}\n")  # fmt: skip
    run_benchmark(p, tmp_path / "o", workers=1)
    assert calls == ["r 2000", "r 3000"]


def test_x1_configs_expand(fake_carla_bench, tmp_path):
    import hybrid_av.eval.benchmark as bm

    want = {"x1_nominal_zeroshot": 90, "x1_a1b": 100, "x1_h1_dev": 80, "x1_validation": 1580}
    for name, n in want.items():
        cfg = yaml.safe_load((bm._ROOT / f"configs/eval/{name}.yaml").read_text())
        assert cfg["backend"] == "carla" and len(bm._tasks(cfg["methods"], cfg["scenarios"], [2000])) == n, (
            name
        )


def test_missing_policy_raises_before_any_sim(fake_carla_bench, tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("backend: carla\nservers: [2000]\nmethods:\n  - {name: p, source: policy, path: nope/missing.pt}\n"
                 "scenarios:\n  - {family: nominal, seeds: [9900, 1]}\n")  # fmt: skip
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        run_benchmark(p, tmp_path / "o", workers=1)
    assert fake_carla_bench.ports_used == []


def test_route_set_column_from_overrides(fake_carla_bench, tmp_path):
    rep = run_benchmark(_cfg(tmp_path, seeds=(9900, 1), overrides="{route_index: 0, route_set: town10hd}"),
                        tmp_path / "o", workers=1)  # fmt: skip
    assert rep.rows[0]["route_set"] == "town10hd"
    rep = run_benchmark(_cfg(tmp_path, seeds=(9900, 1)), tmp_path / "o2", workers=1)
    assert rep.rows[0]["route_set"] == ""


def test_traces_first_five_seeds_and_policies_saved(fake_carla_bench, tmp_path):
    from hybrid_av.policy.io import save_policy
    from hybrid_av.policy.network import CompactPolicy

    save_policy(CompactPolicy(), tmp_path / "pol.pt", {})
    p = tmp_path / "b.yaml"
    p.write_text(f"backend: carla\nservers: [2000]\nmethods:\n  - {{name: pol, source: policy, path: {tmp_path / 'pol.pt'}}}\n"
                 "  - {name: c, source: constant}\nscenarios:\n  - {family: nominal, seeds: [9900, 7]}\n")  # fmt: skip
    run_benchmark(p, tmp_path / "o", workers=1)
    got = sorted(f.name for f in (tmp_path / "o/traces").iterdir())
    assert got == sorted(f"{m}__nominal__{s}.npz" for m in ("pol", "c") for s in range(9900, 9905))
    assert (tmp_path / "o/policies/pol.pt").is_file() and not (tmp_path / "o/policies/c.pt").exists()


def test_run_benchmark_blocks_heldout_by_default(tmp_path):
    from hybrid_av.eval.seeds import HeldoutSeedError

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "backend": "litesim",
                "methods": [{"name": "m", "source": "constant"}],
                "scenarios": [{"family": "nominal", "seeds": [100000, 1]}],
            }
        )
    )
    with pytest.raises(HeldoutSeedError):
        run_benchmark(cfg, tmp_path / "out", workers=1)
    assert not (tmp_path / "out").exists()
