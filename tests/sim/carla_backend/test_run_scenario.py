import importlib.util
import sys
from pathlib import Path

import yaml

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/run_scenario.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_scenario", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_carla_backend_runs_ticks_and_measures(fake_carla, tmp_path, monkeypatch):
    mod = _load()
    routes = tmp_path / "routes.yaml"
    routes.write_text(
        yaml.safe_dump({"nominal": {"town": "Town03_Opt", "start": [0, 0, 0, 0], "goal": [200, 0, 0]}})
    )
    monkeypatch.setattr(mod, "ROUTES", routes)
    out = tmp_path / "out"
    argv = [
        "run_scenario.py",
        "--backend",
        "carla",
        "--town",
        "Town03_Opt",
        "--quality",
        "Low",
        "--ticks",
        "5",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--measure", "--mode", "A", "--out", str(out)])
    mod.main()
    rows = (out / "vram.csv").read_text().splitlines()
    assert rows[0].startswith("backend,town") and rows[1].startswith("carla,Town03_Opt,Low,A,5,")
    assert not fake_carla.last_world.get_settings().synchronous_mode  # the server is restored
    assert fake_carla.last_world.frame >= 15  # 10 settle ticks + 5 steps


def test_longitudinal_map_flag_loads_calibrated_map(fake_carla, tmp_path, monkeypatch):
    mod = _load()
    routes = tmp_path / "routes.yaml"
    routes.write_text(
        yaml.safe_dump({"nominal": {"town": "Town03_Opt", "start": [0, 0, 0, 0], "goal": [200, 0, 0]}})
    )
    monkeypatch.setattr(mod, "ROUTES", routes)
    lm = tmp_path / "lm.yaml"
    lm.write_text(
        yaml.safe_dump({"throttle_gain": 0.5, "throttle_bias": 0.2, "brake_gain": 0.3, "coast_band": 0.4})
    )
    seen = []
    real = mod.LongitudinalMap.from_yaml
    monkeypatch.setattr(
        mod.LongitudinalMap, "from_yaml", classmethod(lambda c, p: seen.append(real(p)) or seen[-1])
    )
    argv = [
        "run_scenario.py",
        "--backend",
        "carla",
        "--town",
        "Town03_Opt",
        "--ticks",
        "2",
        "--longitudinal-map",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, str(lm), "--mode", "A", "--out", str(tmp_path / "o")])
    mod.main()
    assert seen and seen[0].throttle_gain == 0.5


def test_carla_backend_without_route_entry_falls_back_to_spawn_points(
    fake_carla, tmp_path, monkeypatch, caplog
):
    mod = _load()
    routes = tmp_path / "routes.yaml"
    routes.write_text("{}\n")
    monkeypatch.setattr(mod, "ROUTES", routes)
    monkeypatch.setattr(sys, "argv", ["run_scenario.py", "--backend", "carla", "--out", str(tmp_path)])
    mod.main()
    assert "no route in carla_routes.yaml" in caplog.text


def test_steady_state_metrics_use_the_carla_junction_intervals(fake_carla, tmp_path, monkeypatch):
    mod = _load()
    routes = tmp_path / "routes.yaml"
    routes.write_text(
        yaml.safe_dump({"nominal": {"town": "Town03_Opt", "start": [0, 0, 0, 0], "goal": [200, 0, 0]}})
    )
    monkeypatch.setattr(mod, "ROUTES", routes)
    seen = []
    monkeypatch.setattr(mod, "steady_state_metrics", lambda tr, sc, dt: seen.append(sc.junction_s) or {})
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_scenario.py", "--backend", "carla", "--town", "Town03_Opt", "--ticks", "2"]
        + ["--mode", "A", "--out", str(tmp_path / "o")],
    )
    monkeypatch.setattr(mod.CarlaSim, "junction_intervals", lambda self: [(1.0, 2.0)], raising=False)
    mod.main()
    assert seen == [((1.0, 2.0),)]


def test_policy_source_is_called_every_policy_period_with_the_litesim_feature_spec(
    fake_carla, tmp_path, monkeypatch
):
    mod = _load()
    routes = tmp_path / "routes.yaml"
    routes.write_text(
        yaml.safe_dump({"nominal": {"town": "Town03_Opt", "start": [0, 0, 0, 0], "goal": [200, 0, 0]}})
    )
    monkeypatch.setattr(mod, "ROUTES", routes)
    calls, acts = [], []
    real_act = mod.AutonomyStack.act

    class Spy:
        def __init__(self, policy):
            pass

        def __call__(self, z, frame):
            calls.append((z.shape, frame))
            return mod.ExpertPolicy()(z, frame)

    monkeypatch.setattr(mod, "TorchPolicySource", Spy)
    monkeypatch.setattr(mod.AutonomyStack, "act", lambda s, o, a, f: acts.append(a) or real_act(s, o, a, f))
    monkeypatch.setattr(mod, "policy_hash", lambda p: "h")
    ckpt = Path(__file__).resolve().parents[3] / "results/litesim/heldout/policies/base_policy.pt"
    argv = ["run_scenario.py", "--backend", "carla", "--town", "Town03_Opt", "--ticks", "6", "--mode", "A"]
    monkeypatch.setattr(sys, "argv", [*argv, "--source", f"policy:{ckpt}", "--out", str(tmp_path / "o")])
    mod.main()
    assert len(calls) == 3 and {s for s, _ in calls} == {
        (24,)
    }  # 6 ticks / POLICY_PERIOD 2, same z as LiteSim
    assert all(hasattr(f, "z") for _, f in calls)
    assert acts[0] is acts[1] and acts[2] is acts[3] and acts[0] is not acts[2]  # held between policy steps


def test_policy_source_missing_file_fails_fast_before_connecting(fake_carla, tmp_path, monkeypatch):
    import pytest

    mod = _load()
    argv = ["run_scenario.py", "--backend", "carla", "--source", "policy:nope.pt", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="policy checkpoint not found: nope.pt"):
        mod.main()
    assert fake_carla.last_world is None or fake_carla.last_world.frame == 0
