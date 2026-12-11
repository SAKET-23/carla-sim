import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe, report = _load("rig_check_probe"), _load("rig_check_report")


class SkyLidar:
    """Wedge whose first `sky` channels returned nothing (sky rays); the rest split the points evenly."""

    def __new__(cls, fake, raw, sky):
        m = fake.LidarMeasurement(raw_data=raw, channels=64)
        n = len(raw) // 16
        m.get_point_count = lambda c: 0 if c < sky else n // (64 - sky) + (c - sky < n % (64 - sky))
        return m


def wedge(fake, n=6500, span=36.0, z=-1.85, sky=0):
    az = np.radians(np.linspace(0.0, span, n))
    pts = np.stack([20 * np.cos(az), 20 * np.sin(az), np.full(n, z), np.ones(n)], 1).astype(np.float32)
    return (
        SkyLidar(fake, pts.tobytes(), sky)
        if sky
        else fake.LidarMeasurement(raw_data=pts.tobytes(), channels=64)
    )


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


def test_probe_lidar_ppc_min_has_no_bar(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla, n=6100, sky=4)  # 4 sky channels with 0 points, 60 with about 101.7
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    row = probe.case_lidar(fake_carla.last_world, ticks=6, grid=[(0.005, 0.0)])["rows"][0]
    assert row["ppc_min"] == 0 and 100 <= row["ppc_max"] <= 104 and row["pass"] is True


def test_probe_lidar_full_sweep_fails_wedge_bar(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla, span=360.0)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_lidar(fake_carla.last_world, ticks=6, grid=[(0.005, 0.0)])
    assert r["pass"] is False and 359 <= r["rows"][0]["span_deg"] <= 360


def test_probe_imu_rate_and_stamps(fake_carla, monkeypatch):
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_imu(fake_carla.last_world, ticks=200)
    assert r["samples_per_s"] == 200.0 and r["distinct_stamps"] == 200 and r["pass"] is True


def test_probe_semantic_sets_no_dropoff_attribute(fake_carla, monkeypatch):
    # the 0.9.16 semantic lidar blueprint has no dropoff_*: set_attribute raises IndexError like carla does
    def strict(self, key, value):
        if self.id == "sensor.lidar.ray_cast_semantic" and key.startswith("dropoff"):
            raise IndexError(f"attribute '{key}' not found")
        self.attributes[key] = value

    monkeypatch.setattr(fake_carla.ActorBlueprint, "set_attribute", strict)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    assert "IndexError" not in str(probe.case_semantic(fake_carla.last_world).get("error", ""))


def test_probe_height_uses_ground_returns(fake_carla, monkeypatch):
    patch_lidar(monkeypatch, fake_carla, z=-1.85)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_height(fake_carla.last_world, lidar_z=1.9)
    assert abs(r["z_ground_offset"] - -0.05) < 1e-3 and r["pass"] is True


def radar_datum(fake, rows):
    return fake.RadarMeasurement(raw_data=np.array(rows, np.float32).tobytes())


def patch_radar(monkeypatch, fake, rows):
    orig = fake._default_datum
    monkeypatch.setattr(
        fake, "_default_datum", lambda t: radar_datum(fake, rows) if t == "sensor.other.radar" else orig(t)
    )


def clutter(v_car, depth=40.0):
    # [velocity, azimuth, altitude, depth]: ground and building returns at rest swamp the car
    rest = [[0.0, 0.01 * (i % 5), 0.0, 10.0 + i] for i in range(40)] + [[0.0, 0.0, 0.0, depth]] * 10
    return rest + [[v_car, 0.0, 0.0, depth + d] for d in (-0.5, 0.0, 0.5)]


def test_probe_radar_sign_ignores_zero_velocity_clutter(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, clutter(-8.0))
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_sign(fake_carla.last_world, ticks=3)
    assert r["pass"] is True and abs(r["car_velocity"] - -8.0) < 0.1 and r["raw_median_velocity"] == 0.0


def test_probe_radar_sign_positive_fails(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, clutter(8.0))
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    assert probe.case_radar_sign(fake_carla.last_world, ticks=3)["pass"] is False


def test_probe_radar_sign_ignores_off_fov_altitude_returns(fake_carla, monkeypatch):
    # a return at altitude ~ pi/2 (outside the 10 degree vertical FOV) made v / cos(altitude) read 4460 m/s on the pod
    bad = [[-8.0, 0.0, 1.5726, 40.0 - 2.0]] * 5
    patch_radar(monkeypatch, fake_carla, clutter(-8.0) + bad)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_sign(fake_carla.last_world, ticks=3)
    assert r["pass"] is True and abs(r["car_velocity"] - -8.0) < 0.1 and r["car_returns"] == 9
    assert r["car_speed_mps"] == 8.0 and r["car_raw_velocities"] == [-8.0] * 9  # the fake applies set_target_velocity


def test_probe_radar_sign_discards_warmup_returns(fake_carla, monkeypatch):
    # on the pod the car's first ticks read ~4400 m/s (spawn/teleport transient, wheels not yet spinning)
    glitch, good, n = clutter(4440.0), clutter(-8.0), [0]
    orig = fake_carla._default_datum

    def datum(t):
        if t != "sensor.other.radar":
            return orig(t)
        n[0] += 1
        return radar_datum(fake_carla, glitch if n[0] <= probe.RADAR_WARMUP_TICKS else good)

    monkeypatch.setattr(fake_carla, "_default_datum", datum)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_sign(fake_carla.last_world, ticks=3)
    assert r["pass"] is True and abs(r["car_velocity"] - -8.0) < 0.1


def test_probe_radar_sign_drops_nonphysical_speeds(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, clutter(-8.0) + [[4440.0, 0.0, 0.0, 38.0]] * 20)
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_sign(fake_carla.last_world, ticks=3)
    assert r["pass"] is True and r["nonphysical_returns"] > 0 and max(map(abs, r["car_raw_velocities"])) < 50


def test_probe_radar_range_and_car_on_road(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, [[0.0, 0.0, 0.0, d] for d in (118.0, 120.0, 122.0)])
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_range(fake_carla.last_world, ticks=3)
    assert r["in_100_150"] == 9 and r["pass"] is True
    assert abs(r["car_distance_m"] - 120.0) < 1e-6  # waypoint.next(120) from spawn 0


def test_probe_radar_range_reads_car_distance_after_tick(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, [[0.0, 0.0, 0.0, 120.0]])
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    world, orig = fake_carla.FakeWorld, fake_carla.FakeWorld.tick

    def tick(self, seconds=None):
        for a in self.actors.values():  # the car moves during the tick (spawn settling)
            if a.type_id == "vehicle.audi.tt":
                loc = a.transform.location  # a new object, as real CARLA returns copies
                a.transform = fake_carla.Transform(
                    fake_carla.Location(loc.x + 3.0, loc.y, loc.z), a.transform.rotation
                )
        return orig(self, seconds)

    monkeypatch.setattr(world, "tick", tick)
    r = probe.case_radar_range(fake_carla.last_world, ticks=3)
    assert abs(r["car_distance_m"] - 120.0) > 1.0  # not the spawn-time distance


def _stale_ego_until_tick(fake_carla, monkeypatch):
    """Real CARLA: a just-spawned actor reports location (0,0,0) until the next tick."""
    vehicle, world, ticked = fake_carla.Vehicle, fake_carla.FakeWorld, []
    get, tick = vehicle.get_transform, world.tick
    monkeypatch.setattr(
        vehicle, "get_transform", lambda self: get(self) if ticked else fake_carla.Transform()
    )
    monkeypatch.setattr(world, "tick", lambda self, seconds=None: (ticked.append(1), tick(self, seconds))[1])


@pytest.mark.parametrize(("case", "d"), [(probe.case_radar_range, 120.0), (probe.case_radar_sign, 40.0)])
def test_probe_car_is_placed_from_the_ego_spawn_not_a_stale_read(fake_carla, monkeypatch, case, d):
    patch_radar(monkeypatch, fake_carla, [[0.0, 0.0, 0.0, d]])
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    _stale_ego_until_tick(fake_carla, monkeypatch)
    r = case(fake_carla.last_world, ticks=3)
    assert abs(r["car_distance_spawn"] - d) < 1e-6


def test_gate_returns_follows_current_car_distance():
    raw = np.array(
        [[-8.0, 0, 0, 38.0], [-8.0, 0, 0, 28.0], [0.0, 0, 0, 28.0], [-8.0, 0, 0.5, 28.0]], np.float32
    )
    at_spawn = probe.gate_returns(raw, car_dist=40.0, mount_x=2.0, gate_m=5.0)
    now = probe.gate_returns(raw, car_dist=30.0, mount_x=2.0, gate_m=5.0)
    assert at_spawn.tolist() == [[-8.0, 0, 0, 38.0]] and now.tolist() == [[-8.0, 0, 0, 28.0]]


def test_probe_radar_sign_reports_car_distance_each_end(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, clutter(-8.0))
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    r = probe.case_radar_sign(fake_carla.last_world, ticks=3)
    assert abs(r["car_distance_first"] - 40.0) < 1e-6 and abs(r["car_distance_last"] - 40.0) < 1e-6


def test_probe_radar_range_none_beyond_100_fails(fake_carla, monkeypatch):
    patch_radar(monkeypatch, fake_carla, [[0.0, 0.0, 0.0, 60.0]])
    monkeypatch.setattr(probe, "SETTLE_S", 0)
    assert probe.case_radar_range(fake_carla.last_world, ticks=3)["pass"] is False


def test_probe_geolocation_pairs(fake_carla):
    r = probe.case_geolocation(fake_carla.last_world)
    assert r["pass"] is True and len(r["pairs"]) == 7
    assert r["pairs"][1]["x"] == 0.0 and abs(r["pairs"][2]["lat"] - 20.0 / 111320.0) < 1e-9


def test_ladder_uses_training_seed():
    sh = (ROOT / "infra/runpod/x0/rig_check.sh").read_text()
    assert " seed:=0 " in sh or '"seed:=0"' in sh  # stack.launch.py defaults to 100000, a benchmark seed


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


def test_report_skips_non_dict_json(tmp_path):
    _write(tmp_path, "geolocation_pairs.json", [{"lat": 0.0}])  # the probe also dumps a list here
    _write(tmp_path, "lidar.json", {"case": "lidar", "pass": True})
    out = tmp_path / "t.md"
    assert report.main(["--in", str(tmp_path), "--out", str(out)]) == 0
    assert "| lidar | pass" in out.read_text() and "geolocation_pairs" not in out.read_text()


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


def _ladder_run(tmp_path, ws_built):
    repo = tmp_path / "repo"
    (repo / "ros2_ws/install").mkdir(parents=True)
    if ws_built:
        (repo / "ros2_ws/install/setup.bash").write_text("export WS_SOURCED=1\n")
    env = {**os.environ, "OUT_DIR": str(tmp_path / "out"), "RC_REPO": str(repo)}
    return subprocess.run(
        ["bash", str(ROOT / "infra/runpod/x0/rig_check.sh"), "ladder"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ladder_requires_repo_workspace(tmp_path):
    r = _ladder_run(tmp_path, ws_built=False)
    assert r.returncode == 2 and "setup.bash missing" in r.stderr and "colcon build" in r.stderr


def test_ladder_sources_repo_workspace():
    sh = (ROOT / "infra/runpod/x0/rig_check.sh").read_text()
    assert '. "$WS_SETUP"' in sh and sh.index('. "$WS_SETUP"') < sh.index('run_ladder_row "$p"')
    env = {**os.environ, "RIG_CHECK_DRY": "1", "OUT_DIR": "/nonexistent"}
    r = subprocess.run(
        ["bash", str(ROOT / "infra/runpod/x0/rig_check.sh"), "ladder"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "dry: source /workspace/carla-sim/ros2_ws/install/setup.bash" in r.stdout
