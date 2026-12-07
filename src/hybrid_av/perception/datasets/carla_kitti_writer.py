"""OpenPCDet "custom dataset" writer: LiDAR-only, boxes in base_link (detection-3d.md §2)."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_av.perception.base import Box3D
from hybrid_av.types import ObjectClass

_NAME = {
    ObjectClass.CAR: "Car",
    ObjectClass.TRUCK: "Car",  # trucks, buses and vans train as Car
    ObjectClass.PEDESTRIAN: "Pedestrian",
    ObjectClass.CYCLIST: "Cyclist",
}
_CLASS = {"Car": ObjectClass.CAR, "Pedestrian": ObjectClass.PEDESTRIAN, "Cyclist": ObjectClass.CYCLIST}


def append_ids(path: Path, indices: Sequence[int]) -> None:
    """Add `indices` to a split file (one id per line), keeping what is there and skipping duplicates."""
    have = path.read_text().split() if path.exists() else []
    new = [f"{i:06d}" for i in indices if f"{i:06d}" not in have]
    path.write_text("".join(f"{i}\n" for i in have + new))


def append_meta(root: Path, idx: int, town: str, split: str) -> None:
    """One `idx,town,split` row per saved frame (header written once), to check Town10HD is test-only."""
    f = Path(root) / "meta.csv"
    with f.open("a") as fh:
        if fh.tell() == 0:
            fh.write("idx,town,split\n")
        fh.write(f"{idx},{town},{split}\n")


@dataclass(frozen=True, slots=True)
class FrameExtras:
    """Camera channels of one saved frame (X5): left/right RGB (H,W,3) uint8, depth (H,W) m, instance (H,W) uint16,
    semantic (H,W) uint8 train ids; calib: K, T_cam_base, baseline, rig_hash, weather, speeds."""

    left_rgb: np.ndarray
    right_rgb: np.ndarray
    depth: np.ndarray
    instance: np.ndarray
    semantic: np.ndarray
    calib: dict


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


class DetectionWriter:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for d in ("points", "labels", "ImageSets"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def write_frame(
        self, idx: int, points: np.ndarray, boxes: Sequence[Box3D], extras: FrameExtras | None = None
    ) -> None:
        if extras is not None:
            self._write_extras(idx, extras)
        np.save(self.root / f"points/{idx:06d}.npy", np.asarray(points, np.float32))
        lines = [
            f"{b.x:.6f} {b.y:.6f} {b.z:.6f} {b.length:.6f} {b.width:.6f} {b.height:.6f} {b.yaw:.6f} {_NAME[b.cls]}\n"
            for b in boxes
        ]  # KeyError for ObjectClass.UNKNOWN: unlabelled classes must not reach the dataset
        (self.root / f"labels/{idx:06d}.txt").write_text("".join(lines))

    def _write_extras(self, idx: int, ex: FrameExtras) -> None:
        for d in ("images/left", "images/right", "depth", "instance", "semantic", "calib"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(ex.left_rgb, np.uint8)).save(
            self.root / f"images/left/{idx:06d}.png"
        )  # lossless: the segmenter trained on PNG
        Image.fromarray(np.asarray(ex.right_rgb, np.uint8)).save(
            self.root / f"images/right/{idx:06d}.jpg", quality=95
        )
        np.save(self.root / f"depth/{idx:06d}.npy", np.asarray(ex.depth, np.float16))
        Image.fromarray(np.asarray(ex.instance, np.uint16)).save(self.root / f"instance/{idx:06d}.png")
        Image.fromarray(np.asarray(ex.semantic, np.uint8)).save(self.root / f"semantic/{idx:06d}.png")
        (self.root / f"calib/{idx:06d}.json").write_text(json.dumps(ex.calib, default=_json_default))

    def write_split(self, name: str, indices: Sequence[int]) -> None:
        append_ids(self.root / f"ImageSets/{name}.txt", indices)


def read_labels(path: Path) -> list[Box3D]:
    out = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f:
            x, y, z, dx, dy, dz, yaw = map(float, f[:7])
            out.append(Box3D(x, y, z, dx, dy, dz, yaw, _CLASS[f[7]], 1.0))
    return out
