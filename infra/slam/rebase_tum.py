"""Express a TUM trajectory in the frame of its first pose (KITTI LiDAR ground truth starts at identity).

usage: rebase_tum.py IN.tum OUT.tum [--calib CALIB.txt] [--shift S] [--anchor GT.tum] [--ply IN.ply OUT.ply]  -- with a KITTI calib file the poses are camera poses and are moved to the
LiDAR frame (T_lidar = Tr^-1 T_cam Tr) after rebasing. Pure numpy/scipy, runs on the host or in a container.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def _mat(p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.from_quat(p[4:8]).as_matrix(), p[1:4]
    return T


def start_map(tum: np.ndarray, tr: np.ndarray | None = None, anchor: np.ndarray | None = None) -> np.ndarray:
    """4x4 M taking the estimator's world frame to the ground-truth frame: first pose -> identity (or `anchor`, a TUM row of the
    ground truth at the first stamp, for programs that miss the first scans), camera poses moved to the LiDAR frame by Tr."""
    M = np.linalg.inv(_mat(tum[0]))
    if tr is not None:
        M = np.linalg.inv(tr) @ M
    return M if anchor is None else _mat(anchor) @ M


def rebase(tum: np.ndarray, tr: np.ndarray | None = None, anchor: np.ndarray | None = None) -> np.ndarray:
    T = np.array([_mat(p) for p in tum])
    T = start_map(tum, tr, anchor) @ T @ (tr if tr is not None else np.eye(4))
    return np.c_[tum[:, 0], T[:, :3, 3], R.from_matrix(T[:, :3, :3]).as_quat()]


_PLY = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "uint": "<u4",
    "int": "<i4",
    "uint16": "<u2",
    "ushort": "<u2",
}


def _pcd(raw: bytes) -> np.ndarray:  # binary PCD -> structured array
    end = raw.index(b"DATA binary\n") + 12
    h = {ln.split()[0]: ln.split()[1:] for ln in raw[:end].decode().splitlines() if ln.strip()}
    dt = [(n, f"<{t.lower()}{sz}") for n, sz, t in zip(h["FIELDS"], h["SIZE"], h["TYPE"], strict=True)]
    return np.frombuffer(raw[end:], np.dtype(dt), count=int(h["POINTS"][0]))


def _ply(raw: bytes) -> tuple[np.ndarray, bytes]:
    end = raw.index(b"end_header\n") + 11
    head = raw[:end].decode().splitlines()
    k = next(i for i, ln in enumerate(head) if ln.startswith("element vertex"))
    n = int(head[k].split()[2])
    props = []
    for ln in head[k + 1 :]:
        if not ln.startswith("property"):
            break  # a later element (face, camera) starts: only the vertex block is rebased
        props.append(ln.split())
    dt = np.dtype([(p[2], _PLY[p[1]]) for p in props])
    return np.frombuffer(raw[end : end + n * dt.itemsize], dt).copy(), raw[:end]


def rebase_ply(
    src: str, dst: str, tum: np.ndarray, tr: np.ndarray | None = None, anchor: np.ndarray | None = None
) -> None:
    """Move a binary PCD or little-endian PLY (extra properties kept) by the same first-pose rebase; always writes a PLY."""
    raw = Path(src).read_bytes()
    tail = b""
    if src.endswith(".pcd"):
        v = _pcd(raw)
        v = v[[n for n in ("x", "y", "z", "intensity") if n in v.dtype.names]].copy()
        props = "".join(f"property float {n}\n" for n in v.dtype.names)
        head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n{props}end_header\n".encode()
    else:
        v, head = _ply(raw)
        tail = raw[
            len(head) + len(v) * v.dtype.itemsize :
        ]  # other elements (empty faces, camera) kept as they are
    v = v[~np.isnan(v["x"])]
    head = re.sub(rb"element vertex \d+", b"element vertex %d" % len(v), head)
    M = start_map(tum, tr, anchor)
    xyz = np.c_[v["x"], v["y"], v["z"]].astype(float) @ M[:3, :3].T + M[:3, 3]
    for k, c in zip("xyz", xyz.T, strict=True):
        v[k] = c
    Path(dst).write_bytes(head + v.tobytes() + tail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument(
        "--keep-origin",
        action="store_true",
        help="only shift stamps: the estimate already starts in the first-scan frame",
    )
    ap.add_argument("--calib")
    ap.add_argument(
        "--shift",
        type=float,
        default=0.0,
        help="seconds added to every stamp (header stamp -> ground-truth stamp)",
    )
    ap.add_argument(
        "--anchor",
        help="ground-truth TUM: start the estimate at its pose at the first stamp instead of at identity",
    )
    ap.add_argument("--ply", nargs=2)
    a = ap.parse_args()
    tr = None
    if a.calib:
        line = next(ln for ln in Path(a.calib).read_text().splitlines() if ln.startswith("Tr:"))
        tr = np.vstack([np.array(line[3:].split(), float).reshape(3, 4), [0, 0, 0, 1]])
    raw = np.loadtxt(a.src, ndmin=2)
    raw[:, 0] += a.shift
    anchor = None
    if a.anchor:
        gt = np.loadtxt(a.anchor)
        anchor = gt[np.argmin(np.abs(gt[:, 0] - raw[0, 0]))]
        assert abs(anchor[0] - raw[0, 0]) < 0.02, (
            f"no ground-truth pose within 20 ms of the first stamp {raw[0, 0]:.3f}"
        )
    np.savetxt(a.dst, raw if a.keep_origin else rebase(raw, tr, anchor), fmt="%.9f")
    if a.ply:
        rebase_ply(*a.ply, raw, tr, anchor)
