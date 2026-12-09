"""Express a TUM trajectory in the frame of its first pose (KITTI LiDAR ground truth starts at identity).

usage: rebase_tum.py IN.tum OUT.tum [--calib CALIB.txt] [--ply IN.ply OUT.ply]  -- with a KITTI calib file the poses are camera poses and are moved to the
LiDAR frame (T_lidar = Tr^-1 T_cam Tr) after rebasing. Pure numpy/scipy, runs on the host or in a container.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def rebase(tum: np.ndarray, tr: np.ndarray | None = None) -> np.ndarray:
    T = np.tile(np.eye(4), (len(tum), 1, 1))
    T[:, :3, :3] = R.from_quat(tum[:, 4:8]).as_matrix()
    T[:, :3, 3] = tum[:, 1:4]
    T = np.linalg.inv(T[0]) @ T
    if tr is not None:
        T = np.linalg.inv(tr) @ T @ tr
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
    n = int(next(ln for ln in head if ln.startswith("element vertex")).split()[2])
    props = [ln.split() for ln in head if ln.startswith("property")]
    return np.frombuffer(raw[end:], np.dtype([(p[2], _PLY[p[1]]) for p in props]), count=n).copy(), raw[:end]


def rebase_ply(src: str, dst: str, tum: np.ndarray, tr: np.ndarray | None = None) -> None:
    """Move a binary PCD or little-endian PLY (extra properties kept) by the same first-pose rebase; always writes a PLY."""
    raw = Path(src).read_bytes()
    if src.endswith(".pcd"):
        v = _pcd(raw)
        v = v[[n for n in ("x", "y", "z", "intensity") if n in v.dtype.names]].copy()
        props = "".join(f"property float {n}\n" for n in v.dtype.names)
        head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n{props}end_header\n".encode()
    else:
        v, head = _ply(raw)
    v = v[~np.isnan(v["x"])]
    head = re.sub(rb"element vertex \d+", b"element vertex %d" % len(v), head)
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R.from_quat(tum[0, 4:8]).as_matrix(), tum[0, 1:4]
    M = np.linalg.inv(T0) if tr is None else np.linalg.inv(tr) @ np.linalg.inv(T0)
    xyz = np.c_[v["x"], v["y"], v["z"]].astype(float) @ M[:3, :3].T + M[:3, 3]
    for k, c in zip("xyz", xyz.T, strict=True):
        v[k] = c
    Path(dst).write_bytes(head + v.tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--calib")
    ap.add_argument("--ply", nargs=2)
    a = ap.parse_args()
    tr = None
    if a.calib:
        line = next(ln for ln in Path(a.calib).read_text().splitlines() if ln.startswith("Tr:"))
        tr = np.vstack([np.array(line[3:].split(), float).reshape(3, 4), [0, 0, 0, 1]])
    raw = np.loadtxt(a.src, ndmin=2)
    np.savetxt(a.dst, rebase(raw, tr), fmt="%.9f")
    if a.ply:
        rebase_ply(*a.ply, raw, tr)
