"""Build the OpenPCDet infos and gt database from the dataset of gen_detection_dataset.py (detection-3d.md §2).

prepare_pcdet.py --data /workspace/datasets/det

Writes custom_infos_{train,val,test}.pkl, custom_dbinfos_train.pkl and gt_database/ next to the data. Same pickle
layout as OpenPCDet's CustomDataset.get_infos / create_groundtruth_database, but written here because upstream
crashes on frames without boxes (1-D label array) and misses `from pathlib import Path` outside its __main__.
Pure numpy: it does not import pcdet.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]


def read_infos(root: Path, split: str, num_features: int = 4) -> list[dict]:
    infos = []
    for idx in (root / "ImageSets" / f"{split}.txt").read_text().split():
        rows = [ln.split() for ln in (root / "labels" / f"{idx}.txt").read_text().splitlines() if ln.strip()]
        boxes = np.array([r[:7] for r in rows], np.float32).reshape(-1, 7)
        infos.append(
            {
                "point_cloud": {"num_features": num_features, "lidar_idx": idx},
                "annos": {"name": np.array([r[7] for r in rows]), "gt_boxes_lidar": boxes},
            }
        )
    return infos


def points_in_boxes(xyz: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(N, 3) points, (M, 7) boxes (x y z l w h yaw) -> (M, N) bool."""
    d = xyz[None] - boxes[:, None, :3]
    c, s = np.cos(-boxes[:, 6])[:, None], np.sin(-boxes[:, 6])[:, None]
    x, y = c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]
    half = boxes[:, 3:6, None] / 2
    return (abs(x) <= half[:, 0]) & (abs(y) <= half[:, 1]) & (abs(d[..., 2]) <= half[:, 2])


def build_gt_database(root: Path, infos: list[dict]) -> dict[str, list[dict]]:
    out_dir = root / "gt_database"
    out_dir.mkdir(exist_ok=True)
    db: dict[str, list[dict]] = {}
    for info in infos:
        idx, annos = info["point_cloud"]["lidar_idx"], info["annos"]
        boxes = annos["gt_boxes_lidar"]
        if not len(boxes):
            continue
        pts = np.load(root / "points" / f"{idx}.npy")
        inside = points_in_boxes(pts[:, :3], boxes)
        for i, (name, box) in enumerate(zip(annos["name"], boxes)):
            gt = pts[inside[i]].copy()
            gt[:, :3] -= box[:3]
            path = out_dir / f"{idx}_{name}_{i}.bin"
            gt.astype(np.float32).tofile(path)
            db.setdefault(str(name), []).append(
                {"name": str(name), "path": str(path.relative_to(root)), "gt_idx": i,
                 "box3d_lidar": box, "num_points_in_gt": len(gt)}
            )  # fmt: skip
    return db


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--num-features", type=int, default=4, help="columns per point (13 for painted data)")
    a = ap.parse_args(argv)
    root = a.data
    for split in ("train", "val", "test"):
        infos = read_infos(root, split, a.num_features)
        (root / f"custom_infos_{split}.pkl").write_bytes(pickle.dumps(infos))
        print(split, len(infos), "frames")
        if split == "train":
            db = build_gt_database(root, infos)
            (root / "custom_dbinfos_train.pkl").write_bytes(pickle.dumps(db))
            print({k: len(v) for k, v in db.items()}, "gt database objects")


if __name__ == "__main__":
    main()
