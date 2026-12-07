"""EvidenceRecorder: the run_episode on_tick hook that fills a PackWriter (CARLA and LiteSim, one code path)."""

import hashlib
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from hybrid_av.types import ObjectClass
from hybrid_av.viz.evidence.pack import EGO_COLS, PackWriter

RANGE_M = 80.0  # GT actors within this distance of the ego
MIN_FREE_GB = 20.0
_CLS = {
    ObjectClass.CAR: 0,
    ObjectClass.TRUCK: 1,
    ObjectClass.CYCLIST: 2,
    ObjectClass.PEDESTRIAN: 3,
    ObjectClass.UNKNOWN: 0,
}


def check_disk(root: Path, est_bytes: float, min_free_gb: float = MIN_FREE_GB) -> None:
    """Print the estimate; SystemExit if recording would leave less than `min_free_gb` free."""
    probe = next(p for p in (root, *root.parents) if p.exists())
    free = shutil.disk_usage(probe).free
    print(f"evidence: estimated {est_bytes / 1e9:.2f} GB, {free / 1e9:.1f} GB free at {probe}")
    if free - est_bytes < min_free_gb * 1e9:
        raise SystemExit(f"evidence: refusing, would leave under {min_free_gb:.0f} GB free")


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], check=False, capture_output=True, text=True).stdout.strip()
    return {
        "git_sha": run("rev-parse", "HEAD") or None,
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
    }


def file_hashes(paths: dict[str, Path | None]) -> dict[str, str]:
    return {
        k: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
        for k, p in paths.items()
        if p and Path(p).is_file()
    }


def actors_ego_frame(truth, ego) -> np.ndarray:
    """(K,11) id, cls, x, y, z, l, w, h, yaw, vx, vy in the ego frame, for actors within RANGE_M."""
    c, s = np.cos(ego.psi), np.sin(ego.psi)
    rows = []
    for o in truth:
        dx, dy = o.x - ego.x, o.y - ego.y
        if np.hypot(dx, dy) <= RANGE_M:
            rows.append([o.id, _CLS[o.cls], c * dx + s * dy, -s * dx + c * dy, o.z, o.length, o.width, o.height,
                         o.yaw - ego.psi, c * o.vx + s * o.vy, -s * o.vx + c * o.vy])  # fmt: skip
    return np.array(rows, float).reshape(-1, 11)


class EvidenceRecorder:
    """`on_tick(k, obs, truth, out)` runs before sim.step, so the sim's last_sensor_data belongs to `obs`."""

    def __init__(self, root: Path, sim, dt: float, record_every: int = 2, specs=(), safety: bool = False):
        self.sim, self.specs, self.safety, self.record_every = sim, list(specs), safety, record_every
        self.writer = PackWriter(root, dt, record_every)
        self.t0 = datetime.now(timezone.utc)

    def on_tick(self, k, obs, truth, out) -> None:
        e, full = obs.ego, k % self.record_every == 0
        vals = dict.fromkeys(EGO_COLS, 0.0) | {
            "x": e.x, "y": e.y, "psi": e.psi, "vx": e.vx, "vy": e.vy, "ax": out.control.ax,
            "steer": out.command.steer, "throttle": out.command.throttle, "brake": out.command.brake,
            "x_est": np.nan, "y_est": np.nan, "psi_est": np.nan,
        }  # fmt: skip
        raw = {"ego": np.array([vals[c] for c in EGO_COLS])}
        outputs = {"mpc": np.asarray(out.mpc.predicted)[:, 3:5]}
        if self.safety:
            outputs["supervisor"] = np.array([out.level, float(out.aeb), 0.0])
        images = {}
        data = getattr(self.sim, "last_sensor_data", None)
        if data and self.specs:
            from hybrid_av.sim.carla_backend.evidence import extract

            arrays, images = extract(data, self.specs, full)
            raw.update(arrays)
        if full:
            raw["actors"] = actors_ego_frame([*truth, *getattr(self.sim, "static_gt", ())], e)
            if out.trajectory is not None:
                outputs["traj"] = np.column_stack([out.trajectory.x, out.trajectory.y])
        frame = getattr(self.sim, "last_frame", k)
        self.writer.add(
            k, e.t, frame if frame >= 0 else k, full=full, raw=raw, outputs=outputs, raw_images=images
        )

    def finish(self, res, route, scenario: dict, bars=None, extra=None) -> None:
        self.writer.set_static("route_xy", np.column_stack([route.x, route.y]))
        if "lane_edges_xy" in res.trace:
            self.writer.set_static("lane_edges_xy", res.trace["lane_edges_xy"])
        tr = res.trace
        lim = np.interp(tr["route_s"], route.s, route.speed_limit)
        manifest = {
            **git_info(), "host": platform.node(), "start_utc": self.t0.isoformat(),
            "end_utc": datetime.now(timezone.utc).isoformat(), "outcome": {"route_completion": res.route_completion,
            "infractions": res.infractions, "driving_score": res.driving_score}, **scenario,
        }  # fmt: skip
        self.writer.finalize(
            manifest, trace=tr, route_length=route.length, speed_limit=lim, bars=bars, extra=extra
        )
