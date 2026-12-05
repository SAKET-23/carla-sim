"""Generate the segmentation dataset (Plan/03-models/segmentation.md §3): RGB and semantic camera, same pose and frame.

gen_seg_dataset.py --towns Town01,Town03_Opt,Town04,Town05 --frames-per-town 1500 --split train --out DIR --quality Low
(then `--towns Town02 --frames-per-town 800 --split val`, `--towns Town10HD --frames-per-town 1000 --split test`).
The server's quality level is not readable through the API: start_carla.sh writes it to
<quality-dir>/carla-<port>.quality, and this script exits 2 if that file is missing or differs from --quality (ECC-26).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.perception.datasets.carla_kitti_writer import append_meta
from hybrid_av.perception.datasets.carla_seg_writer import SegWriter
from hybrid_av.sim.carla_backend.client import CarlaSimConfig, carla_session
from hybrid_av.sim.carla_backend.traffic import open_collector, weather_params
from hybrid_av.sim.carla_backend.weather import weather_schedule

RIG = Path(__file__).resolve().parents[1] / "configs/sensors/carla_rig.yaml"
REGEN = Path(__file__).resolve().parents[1] / "configs/perception/dataset_regen.yaml"


def check_quality(quality: str, directory: Path, port: int) -> None:
    f = directory / f"carla-{port}.quality"
    got = f.read_text().strip() if f.exists() else None
    if got != quality:
        print(f"refusing to run: {f} says {got!r}, --quality is {quality!r} (ECC-26)", file=sys.stderr)
        sys.exit(2)


def session_dt(a) -> float:
    return CarlaSimConfig().dt  # fixed_delta_seconds of the session


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--towns", required=True, help="comma-separated")
    ap.add_argument("--frames-per-town", type=int, required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality", required=True, choices=["Low", "Epic"])
    ap.add_argument("--quality-dir", type=Path, default=Path("/workspace/logs"))
    ap.add_argument("--stride", type=int, default=10, help="save every Nth tick (0.5 s)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--vehicles", type=int, default=30)
    ap.add_argument("--walkers", type=int, default=50)
    ap.add_argument("--walker-radius", default="8,45", help="respawn ring around the ego, m: LO,HI")
    ap.add_argument("--cyclists", type=int, default=6)
    ap.add_argument("--regen-config", type=Path, default=REGEN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", "2000")))
    a = ap.parse_args(argv)
    check_quality(a.quality, a.quality_dir, a.port)
    cfg = yaml.safe_load(a.regen_config.read_text())
    ring = tuple(float(v) for v in a.walker_radius.split(","))
    ef = cfg["episode_frames"]
    rng = np.random.default_rng(a.seed)
    sched = weather_schedule(-(-a.frames_per_town // ef), a.seed, cfg["weather"])
    writer = SegWriter(a.out)
    idx0 = len(list((a.out / "images").glob("*.png")))  # val/test runs append to the same directory
    n = 0
    for town in a.towns.split(","):
        with carla_session(CarlaSimConfig(host=a.host, port=a.port, town=town, seed=a.seed)) as session:
            c = open_collector(
                session, RIG, ["camera_front", "camera_front_semantic"], a.seed, a.vehicles, a.walkers,
                sensor_tick=(a.stride - 0.5) * session_dt(a), n_cyclists=a.cyclists,
            )  # fmt: skip
            # cameras render only every stride ticks at an unknown phase: poll without blocking every tick and
            # save when RGB and semantic of the same frame id are both there
            saved, ticks, t0, last, town_ids, tags_seen = 0, 0, time.monotonic(), 0, [], set()
            respawn = False
            while saved < a.frames_per_town:
                _, got = c.tick_matched()
                ticks += 1
                if respawn:  # the tick after a saved frame
                    c.refresh_walkers(rng, ring, cfg["far_walker_m"], cfg["navmesh_points"])
                    respawn = False
                if ticks - last > 20 * a.stride + a.warmup:
                    raise RuntimeError(
                        f"{town}: no camera pair for {ticks - last} ticks (camera not firing?)"
                    )
                if got is None or ticks <= a.warmup:
                    continue
                last = ticks
                rgb_d, sem_d = got[1]["camera_front"], got[1]["camera_front_semantic"]
                if saved % ef == 0:
                    session.world.set_weather(weather_params(sched[saved // ef]))
                bgra = np.frombuffer(rgb_d.raw_data, np.uint8).reshape(rgb_d.height, rgb_d.width, 4)
                tags = np.frombuffer(sem_d.raw_data, np.uint8).reshape(sem_d.height, sem_d.width, 4)[
                    :, :, 2
                ]  # ECC-31
                tags_seen.update(np.unique(tags).tolist())
                writer.write_pair(idx0 + n, bgra[:, :, 2::-1], tags)
                append_meta(a.out, idx0 + n, town, a.split)
                town_ids.append(idx0 + n)
                n += 1
                saved += 1
                respawn = True
        writer.write_split(a.split, town_ids)  # per town: a crash keeps the finished towns
        writer.flush_hist(a.split)
        print(
            f"{town}: {saved} frames, {ticks / (time.monotonic() - t0):.2f} ticks/s, semantic tags {sorted(tags_seen)}"
        )


if __name__ == "__main__":
    main()
