"""SGBM stereo accuracy by range against ground-truth depth (V1-E10); writes JSON.

Folder layout: left/*.png right/*.png depth/*.npy (metres). A bag is read with rosbag2_py inside read_bag only.
Metric per pixel: |Z_est - Z_gt| / Z_gt where both are valid and Z_gt <= 100 m. hz and cpu_ms_per_frame time SGBM alone.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_av.sensors.stereo import disparity_sgbm, disparity_to_depth

LEFT, RIGHT, DEPTH = (f"/carla/ego/camera/{n}/image" for n in ("front", "front_right", "front_depth"))
MAX_GT = 100.0


def _img(m) -> np.ndarray:
    dt = np.float32 if m.encoding == "32FC1" else np.uint8
    a = np.frombuffer(bytes(m.data), dt).reshape(m.height, m.width, -1)
    return a[..., 0] if dt is np.float32 else a[..., :3].mean(2).astype(np.uint8)  # grey for rgb8/bgr8/bgra8


def read_bag(bag: str):
    """Yield (left, right, depth) arrays, joining the three topics by header stamp; ROS is imported here only."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    pend: dict[tuple[int, int], dict] = {}
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic in (LEFT, RIGHT, DEPTH):
            m = deserialize_message(data, types[topic])
            slot = pend.setdefault((m.header.stamp.sec, m.header.stamp.nanosec), {})
            slot[topic] = _img(m)
            if len(slot) == 3:
                yield slot[LEFT], slot[RIGHT], slot[DEPTH]


def read_folder(d: Path):
    for p in sorted((d / "left").glob("*.png")):
        yield (
            np.array(Image.open(p).convert("L")),
            np.array(Image.open(d / "right" / p.name).convert("L")),
            np.load(d / "depth" / f"{p.stem}.npy"),
        )


def evaluate(frames, edges: list[float], fx: float, baseline: float) -> dict:
    errs: list[list[float]] = [[] for _ in edges[:-1]]
    valid = [0] * (len(edges) - 1)
    total = [0] * (len(edges) - 1)
    t_sgbm, n_frames = 0.0, 0
    for left, right, gt in frames:
        t0 = time.perf_counter()
        z = disparity_to_depth(disparity_sgbm(left, right), fx, baseline)
        t_sgbm += time.perf_counter() - t0
        n_frames += 1
        ok_gt = np.isfinite(gt) & (gt > 0) & (gt <= MAX_GT)
        for i, (lo, hi) in enumerate(itertools.pairwise(edges)):
            sel = ok_gt & (gt >= lo) & (gt < hi)
            both = sel & np.isfinite(z)
            total[i] += int(sel.sum())
            valid[i] += int(both.sum())
            errs[i].extend((np.abs(z[both] - gt[both]) / gt[both]).tolist())
    bins = [
        {
            "lo": lo,
            "hi": hi,
            "n": valid[i],
            "mean_rel_err": float(np.mean(errs[i])) if errs[i] else None,
            "valid_frac": valid[i] / total[i] if total[i] else None,
        }
        for i, (lo, hi) in enumerate(itertools.pairwise(edges))
    ]
    dt = t_sgbm / max(n_frames, 1)
    return {"bins": bins, "hz": 1.0 / dt if dt else 0.0, "cpu_ms_per_frame": dt * 1000.0}


def main(argv=None, reader=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bag")
    g.add_argument("--folder", type=Path)
    ap.add_argument("--range-bins", default="0,10,20,40,60")
    ap.add_argument("--fx", type=float, default=640.0, help="left focal length in px (1280 px wide, FOV 90)")
    ap.add_argument("--baseline", type=float, default=0.54)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    frames = reader() if reader else read_bag(a.bag) if a.bag else read_folder(a.folder)
    res = evaluate(frames, [float(x) for x in a.range_bins.split(",")], a.fx, a.baseline)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
