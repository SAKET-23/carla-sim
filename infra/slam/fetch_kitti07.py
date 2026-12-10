"""Fetch only what KITTI odometry seq 07 needs for X4 A6-A8 by HTTP range requests (run: uv run --with remotezip python infra/slam/fetch_kitti07.py DEST [N_FRAMES]).

Files, in frame order so a stopped run leaves a contiguous prefix: raw drive 2011_09_30_drive_0027 (= seq 07, same route) OXTS at 100 Hz
(`extract` zip, the first N_FRAMES x 10 packets), synced timestamps and calibration (small files), odometry velodyne and gray image_0/image_1.
Every request has a timeout and is retried: S3 from here stalls single connections for minutes.
"""

import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from remotezip import RemoteZip

B = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
D = "2011_09_30_drive_0027"


def entry_bytes(s: requests.Session, url: str, i) -> bytes:
    lo = i.header_offset
    for _ in range(8):
        try:
            r = s.get(
                url,
                headers={"Range": f"bytes={lo}-{lo + 30 + len(i.filename) + 300 + i.compress_size}"},
                timeout=(10, 30),
            )
            r.raise_for_status()
            n, m = struct.unpack("<HH", r.content[26:30])
            data = r.content[30 + n + m : 30 + n + m + i.compress_size]
            if len(data) == i.compress_size:
                return zlib.decompress(data, -15) if i.compress_type == 8 else data
        except requests.RequestException:
            pass
    raise RuntimeError(f"{i.filename}: 8 failed attempts")


def grab(url: str, dest: Path, keep) -> None:
    with RemoteZip(url) as z:
        infos = sorted(
            (i for i in z.infolist() if keep(i.filename) and not i.is_dir()), key=lambda i: i.filename
        )
    print(url.rsplit("/", 1)[1], len(infos), "files", sum(i.file_size for i in infos) / 1e6, "MB", flush=True)

    def work(i):
        p = dest / i.filename
        if not (p.exists() and p.stat().st_size == i.file_size):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(entry_bytes(s, url, i))

    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))
    with ThreadPoolExecutor(48) as ex:
        list(ex.map(work, infos))


def num_below(f: str, n: int) -> bool:
    stem = Path(f).stem
    return not stem.isdigit() or int(stem) < n


if __name__ == "__main__":
    dest, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1101
    seq = "/sequences/07/"
    grab(B + "raw_data/2011_09_30_calib.zip", dest, lambda f: f.endswith(".txt"))
    grab(
        B + f"raw_data/{D}/{D}_sync.zip",
        dest,
        lambda f: f.endswith(("timestamps.txt", "timestamps_start.txt")),
    )
    grab(
        B + f"raw_data/{D}/{D}_extract.zip",
        dest,
        lambda f: "/oxts/" in f and ("timestamps" in f or num_below(f, n * 10 + 30)),
    )
    grab(
        B + "data_odometry_velodyne.zip",
        dest,
        lambda f: seq + "velodyne/" in f and f.endswith(".bin") and num_below(f, n),
    )
    grab(
        B + "data_odometry_gray.zip",
        dest,
        lambda f: (
            seq in f and f.endswith(".png") and ("/image_0/" in f or "/image_1/" in f) and num_below(f, n)
        ),
    )
