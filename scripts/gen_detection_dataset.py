"""Generate the LiDAR detection dataset (Plan/03-models/detection-3d.md §2) in the OpenPCDet custom layout.

gen_detection_dataset.py --towns Town01,Town03_Opt,Town04,Town05 --frames-per-town 1600 --split train --out DIR
(then `--towns Town02 --split val`, `--towns Town10HD --split test`). Needs a CARLA server; always restores
asynchronous mode. Boxes and scan come from the same snapshot frame (ECC-30).
"""

import argparse
import collections
import hashlib
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from hybrid_av.perception.classes import CARLA_ACTOR_TO_CLASS, CARLA_TAG_TO_TRAIN
from hybrid_av.perception.datasets.carla_kitti_writer import DetectionWriter, FrameExtras, append_meta
from hybrid_av.sensors.calibration import Pinhole
from hybrid_av.sensors.depth import decode_carla_depth
from hybrid_av.sensors.thermal import class_id_from_instance
from hybrid_av.sim.carla_backend import convert
from hybrid_av.sim.carla_backend.client import CarlaSimConfig, carla_session
from hybrid_av.sim.carla_backend.static_gt import static_vehicle_boxes
from hybrid_av.sim.carla_backend.traffic import keep_label, open_collector, weather_params
from hybrid_av.sim.carla_backend.weather import weather_schedule
from hybrid_av.types import ObjectClass

RIG = Path(__file__).resolve().parents[1] / "configs/sensors/carla_rig.yaml"
RIG_V2 = Path(__file__).resolve().parents[1] / "configs/sensors/carla_rig_v2.yaml"
IMAGE_SENSORS = [
    "camera_front",
    "camera_front_right",
    "camera_front_depth",
    "camera_front_instance",
    "camera_front_semantic",
]
R_OPT = np.array(
    [[0.0, -1, 0], [0, 0, -1], [1, 0, 0]]
)  # base_link (x fwd, y left, z up) -> camera optical (x right, y down, z fwd)
REGEN = Path(__file__).resolve().parents[1] / "configs/perception/dataset_regen.yaml"
RANGE, BEV_M = 70.0, 80.0  # label range (m), BEV image extent (m)
MIN_POINTS = {  # LiDAR points inside the box, per class (KITTI-like: small, far classes need fewer)
    ObjectClass.CAR: 10, ObjectClass.TRUCK: 10, ObjectClass.CYCLIST: 5, ObjectClass.PEDESTRIAN: 5,
}  # fmt: skip
POINTS_FLOOR = 3  # no box with fewer points is ever labelled


def points_in_box(pts: np.ndarray, b) -> int:
    d = pts[:, :3] - [b.x, b.y, b.z]
    c, s = math.cos(-b.yaw), math.sin(-b.yaw)
    x, y = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
    return int(np.sum((abs(x) <= b.length / 2) & (abs(y) <= b.width / 2) & (abs(d[:, 2]) <= b.height / 2)))


def lidar_in_base(datum, spec) -> np.ndarray:
    """(N, 4) library-frame points in base_link: sensor frame -> y flip (ECC-08) -> mount (yaw, then offset)."""
    pts = convert.lidar_to_lib(np.frombuffer(datum.raw_data, np.float32))
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + spec.x
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + spec.y
    out[:, 2] = pts[:, 2] + spec.z
    return out


def camera_calib(spec) -> tuple[Pinhole, np.ndarray]:
    """Pinhole intrinsics from the rig attributes and the 4x4 base_link -> optical-frame transform of a camera mount."""
    a = spec.attributes
    cam = Pinhole.from_fov(int(a["image_size_x"]), int(a["image_size_y"]), float(a["fov"]))
    c, s = math.cos(-spec.yaw), math.sin(-spec.yaw)
    R = R_OPT @ np.array([[c, -s, 0.0], [s, c, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ [spec.x, spec.y, spec.z]
    return cam, T


def frame_extras(data: dict, specs: dict, weather: dict, speeds: dict, rig_hash: str) -> FrameExtras:
    """The camera channels of one frame (BGRA datums by sensor id) with their calibration."""
    img = lambda d: np.frombuffer(d.raw_data, np.uint8).reshape(d.height, d.width, 4)
    cam, T = camera_calib(specs["camera_front"])
    calib = {
        "K": [[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], "T_cam_base": T,
        "baseline": abs(specs["camera_front_right"].y - specs["camera_front"].y), "rig_hash": rig_hash,
        "weather": weather, "speeds": speeds,
    }  # fmt: skip
    return FrameExtras(
        left_rgb=img(data["camera_front"])[:, :, 2::-1],
        right_rgb=img(data["camera_front_right"])[:, :, 2::-1],
        depth=decode_carla_depth(img(data["camera_front_depth"])),
        instance=class_id_from_instance(img(data["camera_front_instance"]))[1],
        semantic=CARLA_TAG_TO_TRAIN[img(data["camera_front_semantic"])[:, :, 2]],
        calib=calib,
    )


_ZERO = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


def label_boxes(world, ego, snap, pts: np.ndarray, vis_frac=None, static=(), counts=None, drops=None) -> list:
    """Vehicles and walkers within 70 m with >= 10 LiDAR points inside (or, when `vis_frac(actor)` is given, enough
    visible pixels: `keep_label`), boxed in base_link at snapshot `snap`. `static` is `static_vehicle_boxes(world)`:
    parked cars get the same range and points-in-box rules (no visibility rule: they have no instance id here).
    `counts`, if given, is a Counter that gets the kept boxes under "static" and "dynamic". `drops`, if given, is a
    Counter keyed "kept|range|points:CLASS" for every candidate box."""

    def keep(b, vis) -> bool:
        reason = "range" if math.hypot(b.x, b.y) > RANGE else None
        n = 0 if reason else points_in_box(pts, b)
        if not reason and not (n >= POINTS_FLOOR and keep_label(n, vis, MIN_POINTS[b.cls])):
            reason = "points"
        if drops is not None:
            drops[f"{reason or 'kept'}:{b.cls.name}"] += 1
        return reason is None

    e = snap.find(ego.id)  # ECC-30: poses from the snapshot of the scan's frame, not from a later actor read
    state = convert.ego_from_actor(
        e.get_transform(), e.get_velocity(), e.get_angular_velocity(), e.get_acceleration(), 0.0, lambda p: p
    )
    ego_z = (
        e.get_transform().location.z
    )  # points are in base_link: boxes must be relative to the ego's world z
    boxes = []
    for actor in world.get_actors():
        if actor.id == ego.id or not actor.type_id.startswith(("vehicle.", "walker.")):
            continue
        at = snap.find(actor.id)
        cls = CARLA_ACTOR_TO_CLASS(actor.type_id)
        if at is None or cls == ObjectClass.UNKNOWN:
            continue
        box = actor.bounding_box
        b = convert.bbox_to_box3d(at.get_transform(), box.extent, box.location, state, cls, ego_z)
        if keep(b, vis_frac(actor) if vis_frac else None):
            boxes.append(b)
    n_dynamic = len(boxes)
    for _, cls, box in static:  # a world-frame box is its own transform, with no centre offset
        b = convert.bbox_to_box3d(box, box.extent, _ZERO, state, cls, ego_z)
        if keep(b, None):
            boxes.append(b)
    if counts is not None:
        counts.update(dynamic=n_dynamic, static=len(boxes) - n_dynamic)
    return boxes


def bev_png(pts: np.ndarray, boxes, path: Path, px: int = 800) -> None:
    """Points (white) with the boxes (green) over them, for the G3 box/scan sanity check."""
    img = Image.new("RGB", (px, px))
    scale = px / BEV_M
    to_px = lambda x, y: (px / 2 - y * scale, px / 2 - x * scale)  # forward is up, left is left
    draw = ImageDraw.Draw(img)
    draw.point(
        [to_px(x, y) for x, y in pts[:, :2] if abs(x) < BEV_M / 2 and abs(y) < BEV_M / 2],
        fill=(255, 255, 255),
    )
    for b in boxes:
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        corners = [(b.x + c * dx - s * dy, b.y + s * dx + c * dy) for dx, dy in
                   ((b.length / 2, b.width / 2), (b.length / 2, -b.width / 2), (-b.length / 2, -b.width / 2), (-b.length / 2, b.width / 2))]  # fmt: skip
        draw.polygon([to_px(x, y) for x, y in corners], outline=(0, 255, 0))
    img.save(path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--towns", required=True, help="comma-separated")
    ap.add_argument("--frames-per-town", type=int, required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--render-check", type=int, default=0, help="write this many BEV PNGs with boxes over points"
    )
    ap.add_argument("--stride", type=int, default=10, help="save every Nth tick")
    ap.add_argument("--warmup", type=int, default=50, help="ticks before the first saved frame")
    ap.add_argument("--vehicles", type=int, default=30)
    ap.add_argument("--walkers", type=int, default=50)
    ap.add_argument("--walker-radius", default="8,45", help="respawn ring around the ego, m: LO,HI")
    ap.add_argument("--cyclists", type=int, default=6)
    ap.add_argument("--regen-config", type=Path, default=REGEN)
    ap.add_argument("--images", action=argparse.BooleanOptionalAction, default=False,
                    help="store the camera channels; cameras need rendering, so this turns no_rendering_mode off")  # fmt: skip
    ap.add_argument("--vis-rule", action=argparse.BooleanOptionalAction, default=False,
                    help="also keep boxes with >= 5%% visible pixels (needs instance ids, B1)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", "2000")))
    ap.add_argument(
        "--no-rendering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="no_rendering_mode: ray-cast LiDAR needs no rendering",
    )
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    if a.vis_rule:  # the visibility fraction comes from the instance camera, whose ids B1 checks first
        print("--vis-rule needs the instance-id check (B1, scripts/check_instance_ids.py)", file=sys.stderr)
        sys.exit(2)
    cfg = yaml.safe_load(a.regen_config.read_text())
    ring = tuple(float(v) for v in a.walker_radius.split(","))
    ef = cfg["episode_frames"]
    rng = np.random.default_rng(a.seed)
    sched = weather_schedule(-(-a.frames_per_town // ef), a.seed, cfg["weather"])
    no_rendering = a.no_rendering and not a.images
    rig_hash = hashlib.sha1(RIG_V2.read_bytes()).hexdigest()[:12]
    writer = DetectionWriter(a.out)
    idx0 = len(list((a.out / "points").glob("*.npy")))  # val/test runs append to the same directory
    n, checks = 0, 0
    for town in a.towns.split(","):
        with carla_session(
            CarlaSimConfig(host=a.host, port=a.port, town=town, seed=a.seed, no_rendering=no_rendering)
        ) as session:
            c = open_collector(
                session, RIG_V2 if a.images else RIG, ["lidar", *IMAGE_SENSORS] if a.images else ["lidar"],
                a.seed, a.vehicles, a.walkers, n_cyclists=a.cyclists,
            )  # fmt: skip
            specs = {s.id: s for s in c.specs}
            saved, ticks, t0 = 0, 0, time.monotonic()
            town_ids, respawn = [], False
            labels, label_frames = collections.Counter(), collections.Counter()
            static, gt_kind = static_vehicle_boxes(session.world), collections.Counter()
            drops = collections.Counter()
            for k in range(a.warmup + a.frames_per_town * a.stride):
                snap, data = c.tick()
                ticks += 1
                if (
                    respawn
                ):  # the tick after a saved frame: the new walkers are in the snapshot before the next save
                    c.refresh_walkers(rng, ring, cfg["far_walker_m"], cfg["navmesh_points"])
                    respawn = False
                if (
                    k < a.warmup
                    or (k - a.warmup) % a.stride
                    or None in (data["lidar"], *(data[i] for i in IMAGE_SENSORS if a.images))
                ):
                    continue
                if saved % ef == 0:
                    session.world.set_weather(weather_params(sched[saved // ef]))
                pts = lidar_in_base(data["lidar"], specs["lidar"])
                boxes = label_boxes(
                    session.world, c.ego, snap, pts, static=static, counts=gt_kind, drops=drops
                )
                idx = idx0 + n
                extras = None
                if a.images:
                    vel = {x.id: snap.find(x.id).get_velocity() for x in session.world.get_actors().filter("vehicle.*") if snap.find(x.id)}  # fmt: skip
                    speeds = {i: math.hypot(v.x, v.y) for i, v in vel.items()}
                    extras = frame_extras(data, specs, sched[saved // ef], speeds, rig_hash)
                writer.write_frame(idx, pts, boxes, extras)
                labels.update(b.cls.name for b in boxes)
                label_frames.update({b.cls.name for b in boxes})
                append_meta(a.out, idx, town, a.split)
                town_ids.append(idx)
                n += 1
                saved += 1
                respawn = True
                if checks < a.render_check:
                    (a.out / "render_check").mkdir(exist_ok=True)
                    bev_png(pts, boxes, a.out / f"render_check/{idx:06d}.png")
                    checks += 1
        writer.write_split(a.split, town_ids)  # per town: a crash keeps the finished towns
        print(f"{town}: {saved} frames, {ticks / (time.monotonic() - t0):.2f} ticks/s")
        print(
            f"{town} labels (boxes/frames): "
            + ", ".join(f"{c} {labels[c]}/{label_frames[c]}" for c in sorted(labels))
        )
        print(
            f"{town} GT boxes: {gt_kind['static']} static (parked, of {len(static)} map meshes), {gt_kind['dynamic']} dynamic"
        )
        print(f"{town} candidates (kept/range/points): " + ", ".join(
            f"{c} {drops[f'kept:{c}']}/{drops[f'range:{c}']}/{drops[f'points:{c}']}"
            for c in sorted({k.split(":")[1] for k in drops})
        ))  # fmt: skip
        if not labels["PEDESTRIAN"]:
            print(f"{town}: WARNING 0 pedestrian labels", file=sys.stderr)


if __name__ == "__main__":
    main()
