import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_av.types import ObjectClass
from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.record import actors_ego_frame, check_disk

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/run_scenario.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_scenario_ev", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_litesim_evidence_pack(tmp_path, monkeypatch):
    mod, ev = _load(), tmp_path / "ev"
    argv = ["run_scenario.py", "--seed", "0", "--source", "expert", "--ticks", "30", "--evidence", str(ev)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path / "runs")])
    mod.main()
    p = Pack(ev)
    m = json.loads((ev / "manifest.json").read_text())
    assert m["backend"] == "litesim" and m["seed"] == 0 and m["git_sha"]
    assert {"ego", "actors", "mpc"} <= set(m["streams"])
    assert {"lidar", "radar", "cameras", "detections", "supervisor"} <= set(m["missing"])
    assert p.static("route_xy").shape[1] == 2
    tr = np.load(next((tmp_path / "runs").glob("*/trace.npz")))
    assert np.allclose(p.metric("speed"), tr["vx"][: m["ticks"]])  # same ticks, same numbers
    assert p.get("mpc", 3).shape[1] == 2 and p.get("ego", 4)[3] == pytest.approx(tr["psi"][4])


def test_litesim_safety_records_supervisor(tmp_path, monkeypatch):
    mod, ev = _load(), tmp_path / "ev"
    argv = [
        "run_scenario.py",
        "--seed",
        "0",
        "--source",
        "expert",
        "--ticks",
        "10",
        "--safety",
        "--evidence",
        str(ev),
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path / "runs")])
    mod.main()
    assert Pack(ev).has("supervisor") and Pack(ev).get("supervisor", 2).shape == (3,)


def test_evidence_and_record_are_exclusive(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run_scenario.py", "--backend", "carla", "--record", "a", "--evidence", "b"]
    )
    with pytest.raises(SystemExit):
        _load().main()


def test_actors_in_ego_frame_within_80m():
    ego = SimpleNamespace(x=10.0, y=0.0, psi=np.pi / 2)
    mk = lambda i, x, y: SimpleNamespace(
        id=i,
        cls=ObjectClass.TRUCK,
        x=x,
        y=y,
        z=1.0,
        length=8,
        width=2.5,
        height=3,
        yaw=np.pi / 2,
        vx=0.0,
        vy=4.0,
    )
    a = actors_ego_frame([mk(1, 10.0, 20.0), mk(2, 10.0, 200.0)], ego)
    assert a.shape == (1, 11) and np.allclose(a[0, [0, 1, 2, 3, 8, 9, 10]], [1, 1, 20, 0, 0, 4, 0], atol=1e-9)


def test_disk_guard_prints_and_refuses(tmp_path, monkeypatch, capsys):
    check_disk(tmp_path / "new" / "pack", 1e6)
    assert "estimated" in capsys.readouterr().out
    monkeypatch.setattr("shutil.disk_usage", lambda p: SimpleNamespace(free=int(25e9)))
    with pytest.raises(SystemExit, match="under 20 GB"):
        check_disk(tmp_path, 6e9)
    check_disk(tmp_path, 4e9)


def test_layouts_flag_renders_videos(tmp_path, monkeypatch):
    import shutil

    if not (shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").exists()):
        pytest.skip("no ffmpeg")
    mod, ev = _load(), tmp_path / "ev"
    argv = ["run_scenario.py", "--seed", "0", "--ticks", "12", "--evidence", str(ev), "--layouts", "L1,L5"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path / "runs")])
    mod.main()
    assert (
        (ev / "video/L1.mp4").is_file()
        and (ev / "video/L5.mp4").is_file()
        and (ev / "frames/L5_end.png").is_file()
    )
