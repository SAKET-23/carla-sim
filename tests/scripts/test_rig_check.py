import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe, report = _load("rig_check_probe"), _load("rig_check_report")


def wedge(fake, n=6500, span=36.0, z=-1.85):
    az = np.radians(np.linspace(0.0, span, n))
    pts = np.stack([20 * np.cos(az), 20 * np.sin(az), np.full(n, z), np.ones(n)], 1).astype(np.float32)
    return fake.LidarMeasurement(raw_data=pts.tobytes(), channels=64)


def patch_lidar(monkeypatch, fake, **kw):
    orig = fake._default_datum
    monkeypatch.setattr(
        fake,
        "_default_datum",
        lambda t: wedge(fake, **kw) if t == "sensor.lidar.ray_cast" else orig(t),
    )


def test_probe_lidar_span_and_counts(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_lidar(fake_carla.last_world, ticks=6, grid=[(0.005, 0.0)])
    row = r["rows"][0]
    assert abs(row["span_deg"] - 36.0) <= 0.5
    assert 101 <= row["ppc_min"] <= row["ppc_max"] <= 102
    assert row["counts_sum_ok"] and r["pass"] is True


def test_probe_lidar_full_sweep_fails_wedge_bar(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla, span=360.0)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_lidar(fake_carla.last_world, ticks=6, grid=[(0.005, 0.0)])
    assert r["pass"] is False and 359 <= r["rows"][0]["span_deg"] <= 360


def test_probe_imu_rate_and_stamps(fake_carla, monkeypatch):
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_imu(fake_carla.last_world, ticks=200)
    assert r["samples_per_s"] == 200.0 and r["distinct_stamps"] == 200 and r["pass"] is True


def test_probe_height_uses_ground_returns(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla, z=-1.85)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_height(fake_carla.last_world, lidar_z=1.9)
    assert abs(r["base_link_height_m"] - 0.05) < 1e-3 and r["pass"] is True


def test_probe_main_writes_error_and_exits_zero(tmp_path):
    out = tmp_path / "lidar.json"  # no carla importable here: the case must still produce a file
    assert probe.main(["--case", "lidar", "--out", str(out), "--port", "1"]) == 0
    assert json.loads(out.read_text())["error"] and json.loads(out.read_text())["pass"] is False


def _write(d, name, obj):
    p = Path(d) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def _ladder(d, name, step, pub, wait):
    ph = {
        "phases": {
            k: {"p50": v, "p99": v * 2} for k, v in zip(("step", "publish", "wait"), (step, pub, wait))
        }
    }
    ph["publish_by_sensor"] = {"lidar": {"p50": pub / 2, "p99": pub}}
    _write(d, f"ladder/{name}.json", {"phase_summary": ph})


def test_report_table_columns(tmp_path):
    _ladder(tmp_path, "none", 10.0, 1.0, 4.0)  # 15 ms -> 66.7 ticks/s
    _ladder(tmp_path, "v1_full", 100.0, 400.0, 60.0)  # 560 ms -> 1.79 ticks/s
    _write(tmp_path, "ladder/v2_radars.json", {"error": "no carla"})
    _write(tmp_path, "lidar.json", {"case": "lidar", "pass": True, "rows": []})
    _write(tmp_path, "radar_sign.json", {"case": "radar_sign", "pass": False, "error": "boom"})
    out = tmp_path / "table.md"
    assert report.main(["--in", str(tmp_path), "--out", str(out)]) == 0
    md = out.read_text()
    assert "| profile | ticks/s |" in md and "| case | pass |" in md
    assert "| none | 66.7 |" in md and "| v1_full | 1.8 |" in md
    assert "error=no carla" in md and "| lidar | pass |" in md and "| radar_sign | FAIL |" in md
    assert md.index("### publish by sensor: v1_full") < md.index(
        "### publish by sensor: none"
    )  # slowest first


def test_report_selects_fallback_dt_001(tmp_path):
    ok = {"case": "imu", "pass": True}
    _write(tmp_path, "imu.json", ok)
    _write(tmp_path, "lidar.json", {"case": "lidar", "pass": False, "rows": []})
    out = tmp_path / "t.md"
    report.main(["--in", str(tmp_path), "--out", str(out)])
    assert "dt = 0.01" in out.read_text()
    _write(tmp_path, "lidar.json", {"case": "lidar", "pass": True, "rows": []})
    report.main(["--in", str(tmp_path), "--out", str(out)])
    assert "dt = 0.005" in out.read_text()


def test_rig_check_dry_run(tmp_path):
    env = {**os.environ, "RIG_CHECK_DRY": "1", "OUT_DIR": str(tmp_path)}
    r = subprocess.run(
        ["bash", str(ROOT / "infra/runpod/x0/rig_check.sh"), "lidar", "ladder"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "lidar" in r.stdout and "ladder" in r.stdout
