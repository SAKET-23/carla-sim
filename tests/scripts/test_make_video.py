import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from hybrid_av.eval.recorder import Recorder, to_rgb, write_rig
from hybrid_av.sim.carla_backend.sensors import load_rig

_SPEC = importlib.util.spec_from_file_location(
    "make_video", Path(__file__).resolve().parents[2] / "scripts/make_video.py"
)
mv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mv)


def _trace(n):
    z = np.zeros(n)
    inf = np.zeros(n, np.int8)
    inf[n - 1] = 4
    return {"t": np.arange(n) * 0.05, "vx": z + 10, "steer": z + 0.2, "throttle": z + 0.5, "brake": z,
            "route_s": np.linspace(0, 100, n), "solve_ms": z + 15, "infraction": inf}  # fmt: skip


def _fake_run(tmp_path, n=30, every=2):
    run = tmp_path / "run"
    for k in range(0, n, every):
        (run / "chase").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 180), (k * 8 % 255, 90, 90)).save(run / "chase" / f"{k:06d}.jpg")
    rows = (
        ["view,file,tick,sim_time,carla_frame"]
        + [f"chase,chase/{k:06d}.jpg,{k},{k * 0.05:.4f},{100 + k}" for k in range(0, n, every)]
        + [f"chase,chase/{n:06d}.jpg,{n},{n * 0.05:.4f},{100 + n}"]
    )  # last obs: no trace row
    (run / "frames.csv").write_text("\n".join(rows) + "\n")
    np.savez(run / "trace.npz", **_trace(n))
    (run / "metrics.json").write_text(
        json.dumps({"scenario": "nominal", "seed": 0, "route_completion": 1.0, "driving_score": 99.0})
    )
    return run


def test_load_frames_aligns_ticks_and_drops_untraced(tmp_path):
    run = _fake_run(tmp_path)
    fr = mv.load_frames(run, "chase", 30)
    assert [t for _, t, _ in fr] == list(range(0, 30, 2))
    assert all(abs(st - t * 0.05) < 1e-9 for _, t, st in fr)


def test_hud_draws_and_flags_infraction(tmp_path):
    base = Image.new("RGB", (640, 360), (40, 40, 40))
    tr = _trace(10)
    calm = mv.draw_hud(base, tr, 0, "t", "f")
    flagged = mv.draw_hud(base, tr, 9, "t", "f", pip=base)
    assert calm.size == (640, 360) and calm.tobytes() != base.tobytes()
    assert flagged.tobytes() != calm.tobytes()


def test_ffmpeg_cmd_flags():
    cmd = mv.ffmpeg_cmd("x/%06d.jpg", 10.0, Path("o.mp4"))
    assert {"libx264", "yuv420p", "+faststart"} <= set(cmd) and cmd[cmd.index("-crf") + 1] == "23"


def test_recorder_saves_every_kth_tick_and_skips_missing(tmp_path):
    class Img:
        height, width, raw_data = 4, 6, bytes(4 * 6 * 4)

    class Sim:
        last_frame = 7
        last_sensor_data = {"chase": Img()}  # noqa: RUF012

        def reset(self, sc):
            return SimpleNamespace(ego=SimpleNamespace(t=0.0))

        def step(self, cmd):
            self.last_sensor_data = {"chase": None} if self.k == 2 else {"chase": Img()}
            return None, SimpleNamespace(sim_time=0.05)

        k = 0

        def close(self):
            pass

    sim = Sim()
    rec = Recorder(sim, tmp_path / "rec", ["chase"], every=2)
    rec.reset(None)
    for _ in range(4):
        sim.k = rec.k + 1
        rec.step(None)
    rec.close()
    lines = (tmp_path / "rec/frames.csv").read_text().splitlines()[1:]
    assert [ln.split(",")[2] for ln in lines] == ["0", "4"]
    assert to_rgb(Img()).size == (6, 4)


def test_write_rig_loads_with_flipped_pitch(tmp_path):
    specs = load_rig(write_rig(tmp_path / "rig.yaml", ["chase", "bev"]))
    assert [s.id for s in specs] == ["chase", "bev"] and specs[0].x == -6.5 and specs[1].z == 40.0


@pytest.mark.skipif(not Path(mv.FFMPEG).exists(), reason="no ffmpeg")
def test_end_to_end_mp4_and_gif(tmp_path):
    run = _fake_run(tmp_path, n=60, every=2)  # 30 frames
    out, gif = tmp_path / "o.mp4", tmp_path / "o.gif"
    mv.main(["--run", str(run), "--out", str(out), "--preview-gif", str(gif)])
    assert out.stat().st_size > 1000 and 0 < gif.stat().st_size <= 6_000_000
    assert (
        subprocess.run(
            [mv.FFMPEG, "-v", "error", "-i", str(out), "-f", "null", "-"], check=False, capture_output=True
        ).returncode
        == 0
    )


def test_hud_draws_left_steer():
    tr = _trace(5)
    tr["steer"] = tr["steer"] * 0 - 0.4  # left steer: the bar runs leftwards from the centre
    out = mv.draw_hud(Image.new("RGB", (320, 180)), tr, 2, "route", "done")
    assert out.size == (320, 180)


_BG = (24, 24, 28)


def _lite_trace(n=40, actor_ahead=10.0):
    z = np.zeros(n)
    tr = {"t": np.arange(n) * 0.05, "x": np.arange(n) * 0.5, "y": z.copy(), "psi": z.copy(), "vx": z + 10,
          "steer": z + 0.1, "brake": z, "cross_track": z + 0.3,
          "route_xy": np.column_stack([np.linspace(-20, 80, 100), np.zeros(100)])}  # fmt: skip
    tr["actors_xy"] = np.stack([tr["x"] + actor_ahead, z + 0.0], axis=-1)[:, None, :]
    tr["actors_yaw"] = z[:, None]
    tr["actors_lw"] = np.broadcast_to([4.5, 1.9], (n, 1, 2)).copy()
    return tr


def _pixels(img, color):
    return np.argwhere((np.asarray(img) == color).all(axis=2))  # (row, col)


def test_render_litesim_frame_shape_and_nonblank():
    img = mv.render_litesim_frame(_lite_trace(), 5)
    a = np.asarray(img)
    assert img.size == (720, 720) and (a != _BG).any(axis=2).mean() > 0.01


def test_ego_box_centre_sits_behind_cg_at_screen_centre():
    ys, xs = _pixels(mv.render_litesim_frame(_lite_trace(), 5), mv.EGO_COLOR).T
    assert abs(ys.mean() - (360 + 0.65 * 12)) < 6 and abs(xs.mean() - 360) < 6 and len(ys) > 200


def test_actor_drawn_at_relative_position():
    ys, xs = _pixels(mv.render_litesim_frame(_lite_trace(), 5), mv.ACTOR_COLOR).T
    assert abs(xs.mean() - 360) <= 3 and abs(ys.mean() - (360 - 10 * 720 / 60)) <= 3


def test_litesim_frame_without_actor_keys():
    tr = {k: v for k, v in _lite_trace().items() if not k.startswith("actors")}
    assert mv.render_litesim_frame(tr, 0, size=240).size == (240, 240)


@pytest.mark.skipif(not Path(mv.FFMPEG).exists(), reason="no ffmpeg")
def test_litesim_cli_writes_mp4(tmp_path):
    np.savez(tmp_path / "trace.npz", **_lite_trace(40))
    out = tmp_path / "o.mp4"
    mv.main(["--litesim", str(tmp_path / "trace.npz"), "--out", str(out)])
    assert out.stat().st_size > 1000


def test_actor_left_of_rotated_ego_is_left_and_wide():
    n = 5
    tr = _lite_trace(n)
    psi = 0.7
    tr["x"], tr["y"], tr["psi"] = np.zeros(n), np.zeros(n), np.full(n, psi)
    left = 10 * np.array([-np.sin(psi), np.cos(psi)])  # 10 m to the ego's left
    tr["actors_xy"] = np.broadcast_to(left, (n, 1, 2)).copy()
    tr["actors_yaw"] = np.full((n, 1), psi + np.pi / 2)
    tr["actors_lw"] = np.broadcast_to([8.0, 1.0], (n, 1, 2)).copy()
    ys, xs = _pixels(mv.render_litesim_frame(tr, 2), mv.ACTOR_COLOR).T
    assert abs(xs.mean() - (360 - 120)) <= 3 and abs(ys.mean() - 360) <= 3
    assert abs(np.ptp(xs) - 96) <= 4 and abs(np.ptp(ys) - 12) <= 4


@pytest.mark.parametrize("n", [20, 21])
def test_litesim_frames_always_include_last_tick(n):
    assert mv.litesim_ticks(n, 2)[-1] == n - 1


def test_infraction_banner_persists_after_first_infraction():
    tr = _lite_trace(10)
    inf = np.zeros(10, np.int8)
    inf[6] = 1
    tr["infraction"] = inf
    red = lambda i: (np.asarray(mv.render_litesim_frame(tr, i)) == (255, 80, 80)).all(axis=2).sum()
    assert red(5) == 0 and red(6) > 0 and red(9) > 0


def test_outcome_label(tmp_path):
    def label(**kw):
        m = {"infractions": {"collision_vehicle": 0, "timeout": 0, "blocked": 0}, "deadlock": False,
             "route_completion": 1.0}  # fmt: skip
        m["infractions"].update(kw.pop("inf", {}))
        m.update(kw)
        (tmp_path / "metrics.json").write_text(json.dumps(m))
        return mv.outcome_label(tmp_path / "trace.npz")

    assert label() == "ROUTE DONE"
    assert label(inf={"collision_vehicle": 1}) == "COLLISION"
    assert label(deadlock=True, route_completion=0.3) == "DEADLOCK"
    assert label(inf={"timeout": 1}, route_completion=0.3) == "TIMEOUT"
    assert mv.outcome_label(tmp_path / "nope" / "trace.npz") is None


def test_outcome_label_ood_failure(tmp_path):
    m = {"infractions": {"off_road_m": 3, "collision_vehicle": 0}, "deadlock": False, "route_completion": 1.0,
         "max_lat_accel_ratio": 0.5, "slack_friction_steps": 0}  # fmt: skip
    (tmp_path / "metrics.json").write_text(json.dumps(m))
    (tmp_path / "config.json").write_text(json.dumps({"args": {"family": "wet_curve"}}))
    assert mv.outcome_label(tmp_path / "trace.npz") == "OOD FAILED (off-road)"
    (tmp_path / "config.json").write_text(json.dumps({"args": {"family": "wet_curve"}}))
    m["infractions"]["off_road_m"] = 0
    (tmp_path / "metrics.json").write_text(json.dumps(m))
    assert mv.outcome_label(tmp_path / "trace.npz") == "ROUTE DONE"
    (tmp_path / "metrics.json").write_text(json.dumps({**m, "max_lat_accel_ratio": 1.2}))
    assert mv.outcome_label(tmp_path / "trace.npz") == "OOD FAILED (lateral accel > mu g)"
    (tmp_path / "config.json").unlink()  # no family recorded: keep ROUTE DONE
    assert mv.outcome_label(tmp_path / "trace.npz") == "ROUTE DONE"


def test_outcome_banner_ood_failed_is_red():
    tr = _lite_trace(10)
    img = np.asarray(mv.render_litesim_frame(tr, 9, outcome="OOD FAILED (off-road)"))
    assert (img == (255, 80, 80)).all(axis=2).sum() > 0


def test_outcome_banner_on_last_frame():
    tr = _lite_trace(10)
    img = np.asarray(mv.render_litesim_frame(tr, 9, outcome="COLLISION"))
    assert (img == (255, 80, 80)).all(axis=2).sum() > 0
    assert (np.asarray(mv.render_litesim_frame(tr, 8)) == (255, 80, 80)).all(axis=2).sum() == 0


def test_steer_label_has_direction():
    tr = _lite_trace(3)
    tr["steer"] = tr["steer"] * 0 - 0.48
    assert mv.steer_text(-0.48) == "steer -0.48 (L)" and mv.steer_text(0.3) == "steer +0.30 (R)"


def test_ego_box_drawn_from_trace_geometry():
    tr = _lite_trace(3)
    tr["actors_xy"] = tr["actors_xy"][:, :0]  # ego only
    tr["ego_box"] = np.array([4.7, 1.9, -0.65])
    size, k = 720, 720 / 60.0
    ys, xs = _pixels(mv.render_litesim_frame(tr, 1, size=size), mv.EGO_COLOR).T
    assert abs((ys.max() - ys.min() + 1) / k - 4.7) < 0.15  # heading up: length is vertical
    assert abs((xs.max() - xs.min() + 1) / k - 1.9) < 0.15
    assert abs((ys.max() + ys.min()) / 2 - (size / 2 + 0.65 * k)) < 1.5  # centre sits behind the CG


def test_final_row_appended_for_contact_pose():
    tr = _lite_trace(5)
    tr["final_pose"] = np.array([9.9, 3.0, 1.0, 0.1])  # t, x, y, psi
    tr["final_actors_xy"], tr["final_actors_yaw"] = np.array([[13.0, 1.0]]), np.array([0.0])
    tr["final_actors_lw"] = np.array([[4.5, 1.9]])
    out = mv.with_final_row(tr)
    assert len(out["t"]) == 6 and out["actors_xy"].shape == (6, 1, 2)
    assert (out["x"][-1], out["y"][-1], out["psi"][-1], out["t"][-1]) == (3.0, 1.0, 0.1, 9.9)
    assert tuple(out["actors_xy"][-1, 0]) == (13.0, 1.0) and out["x"][4] == tr["x"][4]
    assert len(mv.with_final_row(_lite_trace(5))["t"]) == 5  # old traces pass through


def test_outcome_colour_green_when_done_red_otherwise():
    tr = _lite_trace(3)
    count = lambda text, col: (
        (np.asarray(mv.render_litesim_frame(tr, 2, outcome=text)) == col).all(axis=2).sum()
    )
    assert count("ROUTE DONE", (80, 220, 100)) > 0 and count("ROUTE DONE", (255, 80, 80)) == 0
    for text in ("COLLISION", "DEADLOCK", "TIMEOUT", "BLOCKED", "ROUTE INCOMPLETE"):
        assert count(text, (255, 80, 80)) > 0 and count(text, (80, 220, 100)) == 0


def test_lane_edges_drawn_when_in_trace():
    tr = _lite_trace()
    plain = np.asarray(mv.render_litesim_frame(tr, 5)).astype(int)
    xs = np.linspace(-20, 80, 100)
    tr["lane_edges_xy"] = np.stack(
        [np.column_stack([xs, np.full(100, y)]) for y in (-5.25, -1.75, 1.75, 5.25)]
    )
    got = np.asarray(mv.render_litesim_frame(tr, 5)).astype(int)
    assert (np.abs(got - plain).sum(axis=2) > 0).sum() > 500


@pytest.mark.skipif(not Path(mv.FFMPEG).exists(), reason="no ffmpeg")
def test_litesim_cli_supervisor_log_draws_hud(tmp_path):
    np.savez(tmp_path / "trace.npz", **_lite_trace(40))
    row = {"state": "TOR", "cause": "camera_lost", "tor_remaining": 7.3, "speed_scale": 0.8, "headway_scale": 1.0,
           "mrm_variant": "", "hazard_lights": False, "behavior": "FOLLOW", "aeb": False}  # fmt: skip
    log = tmp_path / "sup.jsonl"
    log.write_text("\n".join(json.dumps(row) for _ in range(20)))
    png = tmp_path / "last.png"
    mv.main(["--litesim", str(tmp_path / "trace.npz"), "--out", str(tmp_path / "o.mp4"),
             "--supervisor-log", str(log), "--last-png", str(png)])  # fmt: skip
    img = Image.open(png)
    assert img.size == (720, 1008)
    assert np.asarray(img)[720:].any()  # HUD strip is not blank
