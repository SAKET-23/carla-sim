"""CARLA-side rig and capture-mode probes (X0 A17). Run on the pod against a live server; `carla` is imported inside functions.

    rig_check_probe.py --case lidar|imu|radar_range|radar_sign|height|geolocation|semantic --out JSON [--host H --port P]

A case never raises to the caller: any failure becomes {"pass": false, "error": "<reason>"} in the JSON, exit 0 (code is not
edited on the pod, so the next case must still run). LiDAR convention (A4): ring 0 = top laser, points are ordered channel by channel.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SETTLE_S = 0.5  # callbacks arrive on another thread after tick(); wait before reading
GRID = [(0.005, 0.0), (0.005, 0.1), (0.05, 0.0)]  # (dt, sensor_tick) of SL-E14
LIDAR = {
    "channels": "64",
    "range": "100",
    "points_per_second": "1300000",
    "rotation_frequency": "20",
    "upper_fov": "10",
    "lower_fov": "-30",
    "dropoff_general_rate": "0.0",
}  # as carla_rig.yaml / slam_capture.yaml


class Session:
    """Synchronous world at `dt`; destroys what it spawned and restores the settings on exit."""

    def __init__(self, world, dt):
        self.world, self.dt, self.actors = world, dt, []

    def __enter__(self):
        self.saved = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, self.dt
        self.world.apply_settings(s)
        return self

    def __exit__(self, *exc):
        for a in reversed(self.actors):
            if hasattr(a, "stop"):
                a.stop()
            a.destroy()
        self.world.apply_settings(self.saved)

    def spawn(self, type_id, transform, attach_to=None, **attrs):
        bp = self.world.get_blueprint_library().find(type_id)
        for k, v in attrs.items():
            bp.set_attribute(k, str(v))
        actor = self.world.spawn_actor(bp, transform, attach_to=attach_to)
        self.actors.append(actor)
        return actor

    def sensor(self, type_id, parent, x=0.0, z=0.0, **attrs):
        import carla

        out: list = []
        s = self.spawn(type_id, carla.Transform(carla.Location(x=x, z=z)), parent, **attrs)
        s.listen(out.append)
        return out

    def ego(self):
        self.ego_spawn = self.world.get_map().get_spawn_points()[
            0
        ]  # get_transform() reads (0,0,0) until a tick
        return self.spawn("vehicle.tesla.model3", self.ego_spawn)

    def tick(self, n):
        for _ in range(n):
            self.world.tick()
        time.sleep(SETTLE_S)


def _points(d) -> np.ndarray:
    return np.frombuffer(d.raw_data, np.float32).reshape(-1, 4)


def _span_deg(xy) -> float:
    """Angular extent of the points: 360 minus the largest gap between sorted azimuths."""
    a = np.sort(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])))
    return float(360.0 - np.max(np.diff(np.r_[a, a[0] + 360.0])))


def _counts(d):
    return [d.get_point_count(c) for c in range(d.channels)]


def case_lidar(world, ticks=100, grid=GRID):
    rows = []
    for dt, tick in grid:
        with Session(world, dt) as s:
            msgs = s.sensor("sensor.lidar.ray_cast", s.ego(), z=1.9, **LIDAR, sensor_tick=tick)
            s.tick(ticks)
        msgs = msgs[1:] or msgs  # the first message after spawn can be partial
        row = {"dt": dt, "sensor_tick": tick, "msgs": len(msgs), "pass": None}
        if msgs:
            pts = [_points(m) for m in msgs]
            cs = [_counts(m) for m in msgs]
            row |= {
                "points": float(np.median([len(p) for p in pts])),
                "span_deg": float(np.median([_span_deg(p) for p in pts])),
                "ppc_min": min(min(c) for c in cs),
                "ppc_max": max(max(c) for c in cs),
                "counts_sum_ok": all(sum(c) == len(p) for c, p in zip(cs, pts)),
                "frame_gap": float(np.median(np.diff([m.frame for m in msgs]))) if len(msgs) > 1 else None,
            }
            if (
                (dt, tick) == (0.005, 0.0)
            ):  # SL-E14: 36 degree wedges, about 102 points per channel; ppc_min is reported without a bar (sky rays and dropoff empty channels)
                row["pass"] = bool(
                    abs(row["span_deg"] - 36.0) <= 1.0
                    and 100 <= row["ppc_max"] <= 104
                    and row["counts_sum_ok"]
                )
        rows.append(row)
    return {"pass": any(r["pass"] for r in rows), "rows": rows}


def case_imu(world, ticks=200):
    with Session(world, 0.005) as s:
        msgs = s.sensor("sensor.other.imu", s.ego(), z=0.5, sensor_tick=0.0)
        s.tick(ticks)
    stamps = [getattr(m, "timestamp", None) or m.frame for m in msgs]
    rate = len(msgs) / (ticks * 0.005)
    return {
        "samples_per_s": rate,
        "distinct_stamps": len(set(stamps)),
        "pass": abs(rate - 200) <= 2 and len(set(stamps)) == len(msgs),
    }


def _radar(s, ego, **attrs):
    return s.sensor(
        "sensor.other.radar",
        ego,
        x=2.0,
        z=1.0,
        horizontal_fov=30,
        vertical_fov=10,
        points_per_second=5000,
        **attrs,
    )


def _detections(msgs):
    return np.concatenate(
        [np.frombuffer(m.raw_data, np.float32).reshape(-1, 4) for m in msgs] or [np.zeros((0, 4), np.float32)]
    )


def _car(s, ego, d, parked=True):
    """A car `d` m down the road from the ego (map waypoint, so it is on the road, not in a building)."""
    import carla

    e = s.ego_spawn.location
    wp = s.world.get_map().get_waypoint(e).next(d)[0].transform
    loc = carla.Location(wp.location.x, wp.location.y, wp.location.z + 0.5)
    s.car_distance_spawn = math.hypot(loc.x - e.x, loc.y - e.y)  # visible if the car is misplaced
    car = s.spawn("vehicle.audi.tt", carla.Transform(loc, wp.rotation))
    if parked:
        car.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    return car


def case_radar_range(world, ticks=20):
    with Session(world, 0.05) as s:
        ego = s.ego()
        msgs = _radar(s, ego, range=150)
        car = _car(s, ego, 120.0)
        s.tick(ticks)
        e, c = (
            ego.get_transform().location,
            car.get_transform().location,
        )  # after the ticks: spawn settles first
    depth = _detections(msgs)[:, 3]
    far = depth[(depth >= 100) & (depth <= 150)]
    return {
        "car_distance_spawn": s.car_distance_spawn,
        "car_distance_m": math.hypot(
            c.x - e.x, c.y - e.y
        ),  # straight line to the car placed 120 m along the road
        "detections": len(depth),
        "in_100_150": len(far),
        "max_depth": float(depth.max()) if len(depth) else None,
        "pass": bool(len(far)),
    }


RADAR_WARMUP_TICKS = (
    20  # the car's first ticks after spawn read ~4400 m/s on the pod; wait for it to reach speed
)


def gate_returns(raw, car_dist, mount_x, gate_m):
    """Moving, in-FOV returns within `gate_m` of the car's CURRENT range (sensor-to-car = centre distance - mount_x)."""
    return raw[
        (abs(raw[:, 3] - (car_dist - mount_x)) <= gate_m)
        & (abs(raw[:, 1]) < 0.15)
        & (abs(raw[:, 2]) <= math.radians(5.0))
        & (abs(raw[:, 0]) > 1.0)
    ]


def case_radar_sign(world, ticks=20, speed=8.0, gate_m=5.0):
    """A car approaches the stationary ego: through our converter and compensation the closing speed must be about -speed."""
    import carla

    from hybrid_av.sim.carla_backend.convert import radar_to_lib
    from hybrid_av.tracking.radar import RadarExtrinsic, compensated_range_rate
    from hybrid_av.types import EgoState

    d, mount_x = 40.0, 2.0
    with Session(world, 0.05) as s:
        ego = s.ego()
        msgs = _radar(s, ego, range=100)
        car = _car(s, ego, d, parked=False)
        car_distance_spawn = s.car_distance_spawn
        car.apply_control(
            carla.VehicleControl(manual_gear_shift=True, gear=0)
        )  # neutral: locked wheels slowed it to 2.4 m/s
        dist_by_frame = {}  # car-to-ego distance after each measured tick; the car closes 0.4 m per tick
        for i in range(RADAR_WARMUP_TICKS + ticks):
            e, c = ego.get_transform().location, car.get_transform().location
            n = math.hypot(e.x - c.x, e.y - c.y) or 1.0
            car.set_target_velocity(carla.Vector3D(speed * (e.x - c.x) / n, speed * (e.y - c.y) / n, 0.0))
            frame = world.tick()
            if i >= RADAR_WARMUP_TICKS:
                e, c = ego.get_transform().location, car.get_transform().location
                dist_by_frame[frame] = math.hypot(e.x - c.x, e.y - c.y)
        car_speed = car.get_velocity()
        car_speed = math.hypot(car_speed.x, car_speed.y)  # was it moving at the end?
        time.sleep(SETTLE_S)
    # returns from warm-up frames (the ~4400 m/s transient) have no entry in dist_by_frame and are dropped; the rest are
    # gated by the car's distance at their own frame (the gate must follow the approaching car, not the spawn distance)
    kept = [(m, dist_by_frame[m.frame]) for m in msgs if m.frame in dist_by_frame]
    raw = _detections([m for m, _ in kept])
    near = np.concatenate(
        [gate_returns(_detections([m]), dist, mount_x, gate_m) for m, dist in kept]
        or [np.zeros((0, 4), np.float32)]
    )
    nonphysical = int(
        (abs(near[:, 0]) > 3 * speed).sum()
    )  # reported, not hidden: no car closes at 3x its commanded speed
    near = near[abs(near[:, 0]) <= 3 * speed]
    ext, ego_at_rest = RadarExtrinsic("rig_check", mount_x, 0.0, 1.0, 0.0), EgoState(0, 0, 0, 0, 0, 0, 0)
    v = [compensated_range_rate(det, ext, ego_at_rest) for det in radar_to_lib(near, "rig_check")]
    car_v = float(np.median(v)) if v else None
    return {
        "car_velocity": car_v,
        "car_distance_spawn": car_distance_spawn,
        "car_returns": len(v),
        "nonphysical_returns": nonphysical,
        "car_speed_mps": car_speed,
        "car_distance_first": dist_by_frame[min(dist_by_frame)],
        "car_distance_last": dist_by_frame[max(dist_by_frame)],
        "car_raw_velocities": [float(x) for x in near[:, 0]],
        "raw_median_velocity": float(np.median(raw[:, 0])) if len(raw) else None,  # about 0: clutter
        "expects": f"{-speed} +- 2 (negative toward the sensor)",
        "pass": car_v is not None and abs(car_v + speed) <= 2.0,
    }


def case_height(world, lidar_z=1.9):
    from hybrid_av.sensors.lidar_fields import ring_from_counts

    with Session(world, 0.05) as s:
        msgs = s.sensor("sensor.lidar.ray_cast", s.ego(), z=lidar_z, **LIDAR, sensor_tick=0.0)
        s.tick(5)
    m = msgs[-1]
    pts, ring = _points(m), ring_from_counts(_counts(m))
    ground = pts[(ring >= m.channels // 2) & (pts[:, 2] < -lidar_z / 2)]  # lower beams, well below the sensor
    if len(ground) < 100:
        raise RuntimeError(f"only {len(ground)} ground returns")
    z = float(np.median(ground[:, 2]))
    # base_link is taken as the ego actor origin; the lidar sits lidar_z above it; the offset is base_link's z the road lies at z = -(lidar_z + z) in base_link (M1-C4 z_ground_offset)
    return {
        "ground_returns": len(ground),
        "ground_z_lidar_frame": z,
        "z_ground_offset": -(
            lidar_z + z
        ),  # M1-C4: ground z in base_link, negative; the height above the road is -this
        "pass": True,
    }


def case_geolocation(world):
    import carla

    m = world.get_map()
    locs = [carla.Location(0.0, 0.0, 0.0)] + [t.location for t in m.get_spawn_points()[:6]]
    pairs = []
    for loc in locs:
        g = m.transform_to_geolocation(loc)
        pairs.append(
            {"x": loc.x, "y": loc.y, "z": loc.z, "lat": g.latitude, "lon": g.longitude, "alt": g.altitude}
        )
    return {"map": m.name, "pairs": pairs, "pass": True}


def case_semantic(world):
    with Session(world, 0.05) as s:
        ego = s.ego()
        # 0.9.16's semantic lidar blueprint has no dropoff_* attributes
        attrs = {k: v for k, v in LIDAR.items() if not k.startswith("dropoff")}
        msgs = s.sensor("sensor.lidar.ray_cast_semantic", ego, z=1.9, **attrs, sensor_tick=0.0)
        other = _car(s, ego, 8.0)
        s.tick(5)
    m = msgs[-1]
    n = sum(_counts(m))
    size = len(m.raw_data) // n if n else 0
    dtype = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")])
    ids = set(np.frombuffer(m.raw_data, dtype)["idx"].tolist()) if size == dtype.itemsize else set()
    return {
        "record_bytes": size,
        "counts_sum_equals_points": len(m.raw_data) == n * size,
        "instance_equals_actor_id": other.id in ids,
        "pass": size == dtype.itemsize,
    }


CASES = {c[5:]: f for c, f in globals().items() if c.startswith("case_")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args(argv)
    try:
        import carla

        client = carla.Client(a.host, a.port)
        client.set_timeout(60.0)
        res = CASES[a.case](client.get_world())
    except Exception as e:  # noqa: BLE001 - recorded, the runbook continues with the next case
        res = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    Path(a.out).write_text(json.dumps({"case": a.case, **res}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
