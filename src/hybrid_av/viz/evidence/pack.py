"""Evidence pack on disk (evidence-recording.md section 2): writer and reader.

Array formats (ego frame = base_link: x forward, y left, metres), one array per stream per tick:
  ego (len(EGO_COLS),) | lidar (N,4) x y z intensity, stored float16 | radar (M,5) range, azimuth (ego frame), altitude,
  Doppler (CARLA semantics: negative = toward the sensor), sensor index | actors (K,11) id, cls, x, y, z, l, w, h, yaw, vx, vy (cls = CLASSES index)
  detections (D,9) x y z l w h yaw score cls | tracks (T,6) id x y vx vy cls | predictions (T,H,3) x y sigma
  costmap / bev_gt (H,W) uint8 class ids, square, row 0 = +x, covering +-manifest["bev_range"] m
  pose (4,) x y psi (world, estimated) cov_trace | mpc (N+1,2) and traj (M,2) world xy | supervisor (3,) level, aeb, tor_s
  watchdog (K,4) node index (manifest["watchdog_nodes"]), last heartbeat s, deadline s, state (0 ok 1 late 2 dead).
Images: raw/cam/<id>/<tick>.jpg (RGB, q85) or .png (uint8 class ids); outputs/seg/<id>/<tick>.png (predicted class ids).
Static arrays (route_xy, lane_edges_xy) live in raw/static.npz. Raw arrays are in raw/shard_NNNN.npz and outputs arrays in
outputs/shard_NNNN.npz, SHARD ticks per shard, keys "<stream>@<tick>". Streams a run never produced are absent from
manifest["streams"] and listed in manifest["missing"].
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_av.viz.evidence.metrics import CLASSES, perception_counts, seg_iou

SHARD = 100
EGO_COLS = (
    "x",
    "y",
    "z",
    "psi",
    "vx",
    "vy",
    "ax",
    "steer",
    "throttle",
    "brake",
    "gear",
    "x_est",
    "y_est",
    "psi_est",
)
EXPECTED = (
    "ego", "cameras", "lidar", "radar", "actors", "detections", "tracks", "predictions", "segmentation", "costmap",
    "bev_gt", "pose", "mpc", "supervisor", "watchdog",
)  # fmt: skip
_IMG_STREAM = {"raw": "cameras", "out": "segmentation"}
_SUB = {"raw": "raw/cam", "out": "outputs/seg"}
BEV_GROUND = ("road", "sidewalk")  # flat-ground classes from IPM; objects (CLASSES) come from 3D boxes
BEV_NAMES = ("bg", *CLASSES, *BEV_GROUND)  # BEV semantic ids: 0 background, 1..4 CLASSES, 5.. ground
_NSEG = len(BEV_NAMES)


def _save_image(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img, Image.Image):
        img.convert("RGB").save(path.with_suffix(".jpg"), quality=85)
    else:
        Image.fromarray(np.asarray(img, np.uint8)).save(path.with_suffix(".png"))


class PackWriter:
    def __init__(self, root, dt: float, record_every: int = 1):
        self.root, self.dt, self.record_every = Path(root), dt, record_every
        self.root.mkdir(parents=True, exist_ok=True)
        self._buf = {"raw": {}, "outputs": {}}
        self._shard = {"raw": 0, "outputs": 0}
        self._frames: list[dict] = []
        self._streams: set[str] = set()
        self._cams: dict[str, set[str]] = {"raw": set(), "out": set()}
        self._percep: dict[int, dict] = {}
        self._static: dict[str, np.ndarray] = {}

    def set_static(self, name: str, arr) -> None:
        self._static[name] = np.asarray(arr)

    def add(
        self, tick, sim_time, frame_id, *, full=True, raw=None, outputs=None, raw_images=None, out_images=None
    ):
        self._frames.append(
            {"tick": tick, "sim_time": f"{sim_time:.4f}", "frame_id": frame_id, "full": int(full)}
        )
        for kind, arrays in (("raw", raw or {}), ("outputs", outputs or {})):
            for name, a in arrays.items():
                a = np.asarray(a)
                self._buf[kind][f"{name}@{tick}"] = a.astype(np.float16) if name == "lidar" else a
                self._streams.add(name)
        for kind, imgs in (("raw", raw_images or {}), ("out", out_images or {})):
            for cid, img in imgs.items():
                _save_image(self.root / _SUB[kind] / cid / f"{tick:06d}", img)
                self._cams[kind].add(cid)
                self._streams.add(_IMG_STREAM[kind])
        a, b = (raw or {}).get("actors"), (outputs or {}).get("detections")
        if a is not None and b is not None:
            self._percep[tick] = perception_counts(np.asarray(a), np.asarray(b))
        pose, ego = (outputs or {}).get("pose"), (raw or {}).get("ego")
        if pose is not None and ego is not None:
            self._percep.setdefault(tick, {})["pos_err"] = float(np.hypot(pose[0] - ego[0], pose[1] - ego[1]))
        c, g = (outputs or {}).get("costmap"), (outputs or {}).get("bev_gt")
        if c is not None and g is not None:
            self._percep.setdefault(tick, {}).update(
                {f"iou_{n}": v for n, v in zip(BEV_NAMES, seg_iou(c, g, _NSEG), strict=True)}
            )
        if (tick + 1) % SHARD == 0:
            self._flush()

    def _flush(self) -> None:
        for kind in ("raw", "outputs"):
            if self._buf[kind]:
                d = self.root / kind
                d.mkdir(exist_ok=True)
                np.savez_compressed(d / f"shard_{self._shard[kind]:04d}.npz", **self._buf[kind])
                self._shard[kind] += 1
                self._buf[kind] = {}

    def finalize(
        self, manifest: dict, *, trace=None, route_length=None, speed_limit=None, bars=None, extra=None
    ):
        from hybrid_av.viz.evidence.tickmetrics import per_tick_rows, summarize

        self._flush()
        if self._static:
            np.savez_compressed(self.root / "raw" / "static.npz", **self._static)
        n = len(self._frames)
        rows = per_tick_rows(self._frames, self._percep, trace, self.dt, route_length, speed_limit)
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with (self.root / "metrics_per_tick.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)
        with (self.root / "frames.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, ["tick", "sim_time", "frame_id", "full"])
            w.writeheader()
            w.writerows(self._frames)
        if self._cams["raw"] or self._cams["out"]:
            manifest = {
                **manifest,
                "cameras": sorted(self._cams["raw"]),
                "seg_cameras": sorted(self._cams["out"]),
            }
        m = {
            "bev_range": 50.0, **manifest, "ticks": n, "dt": self.dt, "record_every": self.record_every,
            "bars": bars or {}, "streams": sorted(self._streams),
            "missing": [s for s in EXPECTED if s not in self._streams],
        }  # fmt: skip
        (self.root / "manifest.json").write_text(json.dumps(m, indent=2))
        col = lambda c: np.array([r.get(c, np.nan) for r in rows], float)
        (self.root / "metrics.json").write_text(
            json.dumps(
                {"summary": summarize(col, n, bars or {}), "bars": bars or {}, **(extra or {})}, indent=2
            )
        )


class Pack:
    """Read side. `get(stream, tick)` is None when that tick holds no such stream; `has(stream)` is a manifest lookup."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        with (self.root / "frames.csv").open() as f:
            self.frames = [
                {k: (float(v) if k == "sim_time" else int(v)) for k, v in r.items()}
                for r in csv.DictReader(f)
            ]
        with (self.root / "metrics_per_tick.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.columns = list(rows[0]) if rows else []
        self._cols = {
            c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in self.columns
        }
        self._shards: dict[tuple[str, str, int], dict] = {}
        self._frame = {r["tick"]: r for r in self.frames}

    def has(self, stream: str) -> bool:
        return stream in self.manifest["streams"]

    def ticks(self) -> list[int]:
        return [r["tick"] for r in self.frames if r["full"]]

    def frame(self, tick: int) -> dict:
        return self._frame[tick]

    def metric(self, name: str) -> np.ndarray:
        return self._cols[name]

    def summary(self, tick: int) -> dict:
        """metrics.json's summary computed over ticks 0..tick (the running numbers drawn on screen)."""
        from hybrid_av.viz.evidence.tickmetrics import summarize

        nan = np.full(len(self.frames), np.nan)
        return summarize(lambda c: self._cols.get(c, nan)[: tick + 1], tick + 1, self.manifest["bars"])

    def metrics_summary(self) -> dict:
        """metrics.json's whole-pack summary (what offline passes add after the run)."""
        return json.loads((self.root / "metrics.json").read_text())["summary"]

    def at(self, name: str, tick: int) -> float:
        """The metric for `tick` (NaN when the column is absent)."""
        return float(self._cols[name][tick]) if name in self._cols else float("nan")

    def get(self, stream: str, tick: int):
        for kind, stem in (
            ("raw", "shard"),
            ("outputs", "shard"),
            ("outputs", "bev"),
            ("outputs", "det"),
        ):  # bev, det: offline evidence_seg.py, evidence_det.py
            sh = self._shards.get((stem, kind, tick // SHARD))
            if sh is None:
                p = self.root / kind / f"{stem}_{tick // SHARD:04d}.npz"
                sh = self._shards[(stem, kind, tick // SHARD)] = dict(np.load(p)) if p.is_file() else {}
            if f"{stream}@{tick}" in sh:
                return sh[f"{stream}@{tick}"]
        return None

    def image(self, kind: str, cid: str, tick: int):
        """kind raw or out: a PIL RGB image (jpg) or a uint8 class-id array (png); None when not recorded."""
        base = self.root / _SUB[kind] / cid / f"{tick:06d}"
        if base.with_suffix(".jpg").is_file():
            return Image.open(base.with_suffix(".jpg")).convert("RGB")
        if base.with_suffix(".png").is_file():
            return np.array(Image.open(base.with_suffix(".png")))
        return None

    def ego_mask(self, cam: str):
        """(H,W) bool of the ego-body pixels evidence_seg.py found for `cam`; None when it has not run."""
        p = self.root / "outputs" / f"ego_mask_{cam}.png"
        return np.array(Image.open(p)) > 0 if p.is_file() else None

    def static(self, name: str):
        p = self.root / "raw/static.npz"
        if not p.is_file():
            return None
        with np.load(p) as z:
            return z[name] if name in z.files else None
