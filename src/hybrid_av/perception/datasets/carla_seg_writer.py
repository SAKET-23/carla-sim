"""Segmentation pair writer: RGB PNG plus train-id PNG (255 = ignore)."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_av.perception.classes import CARLA_TAG_TO_TRAIN
from hybrid_av.perception.datasets.carla_kitti_writer import append_ids


class SegWriter:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for d in ("images", "labels"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._hist = np.zeros(256, np.int64)  # pixels per train id (255 = ignore) since the last flush

    def write_pair(self, idx: int, rgb: np.ndarray, tags: np.ndarray) -> None:
        Image.fromarray(np.asarray(rgb, np.uint8)).save(self.root / f"images/{idx:06d}.png")
        train = CARLA_TAG_TO_TRAIN[np.asarray(tags, np.uint8)]
        Image.fromarray(train).save(self.root / f"labels/{idx:06d}.png")
        self._hist += np.bincount(train.ravel(), minlength=256)

    def write_split(self, name: str, indices) -> None:
        append_ids(self.root / f"{name}.txt", indices)

    def flush_hist(self, split: str) -> None:
        """Merge the pixel counts into hist_<split>.json (train id -> count) and reset."""
        f = self.root / f"hist_{split}.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        for i in np.flatnonzero(self._hist):
            old[str(i)] = old.get(str(i), 0) + int(self._hist[i])
        f.write_text(json.dumps(old, sort_keys=True))
        self._hist[:] = 0
