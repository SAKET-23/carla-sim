"""carla_bridge: owns CarlaSim and the tick, publishes the CARLA topics of interfaces.md section 14.

Mirrors litesim_node: tick 0 publishes the reset observation without stepping, `strict_peers` waits for the
whole stack before tick 0. `carla` is only imported inside CarlaSim."""

import array
import json
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from hybrid_av_msgs.msg import RouteInfo, Track, TrackArray, TrafficContext, VehicleCommand
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix, NavSatStatus, PointCloud2, PointField
from tf2_ros import TransformBroadcaster

from hybrid_av.safety.fallback import DT, FallbackConfig, bridge_stop
from hybrid_av.scenarios import make_scenario
from hybrid_av.sensors.depth import decode_carla_depth
from hybrid_av.sensors.lidar_fields import LIDAR_DTYPE, assemble_sweep
from hybrid_av.sim.carla_backend import convert as CC
from hybrid_av.sim.carla_backend.client import CarlaSimConfig, substeps
from hybrid_av.sim.carla_backend.fleet import parse_spawns
from hybrid_av.sim.carla_backend.routes import carla_scenario
from hybrid_av.sim.carla_backend.sensors import load_rig as load_specs
from hybrid_av.sim.carla_backend.sensors import rig_world_dt
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.types import EgoState
from hybrid_av_nodes import bridge_core as B
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import attach_health
from hybrid_av_nodes.rig import enabled_radars, load_rig
from hybrid_av_nodes.tick_loop import CommandMailbox, TickLoop

PEER_SETTLE_S = 0.5
PEER_WAIT_S = 30.0
_SIDES = ("front", "rear", "left", "right")
_RADAR_FIELDS = ("x", "y", "z", "velocity", "azimuth", "altitude", "depth")
# rig-v2 image sensors: id -> (topic stem, encoding, frame_id, publishes camera_info)
_V2_IMAGES = {
    "camera_front_right": ("front_right", "rgb8", "camera_front_right_optical", True),
    "camera_front_depth": ("front_depth", "32FC1", "camera_front_optical", False),
    "camera_front_instance": ("front_instance", "bgra8", "camera_front_optical", True),
}
_SEMANTIC_RAW = np.dtype(  # CARLA-docs record of sensor.lidar.ray_cast_semantic; to confirm in B2
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("index", "<u4"), ("tag", "<u4")]
)
_SEMANTIC_OUT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("tag", "<u4"), ("index", "<u4")])


def p50_p99(ms: list[float]) -> dict[str, float]:
    return {"p50": float(np.percentile(ms, 50)), "p99": float(np.percentile(ms, 99))} if ms else {}


def _bgra(d) -> np.ndarray:
    return np.frombuffer(d.raw_data, np.uint8).reshape(d.height, d.width, 4)


_V2_CONVERT = {
    "rgb8": lambda d: B.image_bgra_to_rgb(d.raw_data, d.width, d.height),
    "32FC1": lambda d: decode_carla_depth(_bgra(d)),
    "bgra8": _bgra,  # as CARLA encodes it: V1-T5 class_id_from_instance takes it unchanged
}


class CarlaBridge(Node):
    def __init__(self) -> None:
        super().__init__("carla_bridge")
        p = self.declare_parameter
        self.town = p("town", "").value
        self.scenario_name = p("scenario", "nominal").value
        self.seed = int(p("seed", 0).value)
        self.quality = p("quality", "Low").value
        self.sensors = p("sensors", "").value  # rig yaml; empty = no sensors
        groups = [
            g for g in p("groups", "").value.split(",") if g
        ]  # rig groups, comma-separated; empty = enabled sensors
        self.groups = frozenset(groups) if groups else None
        self.world_dt = rig_world_dt(self.sensors) if self.sensors else None  # capture mode: 0.005
        self.n_wedges = substeps(CarlaSimConfig(world_dt=self.world_dt))  # world ticks per stack step
        self.routes = p("routes", "").value  # carla_routes.yaml; empty = next to the rig's configs/
        self.bg_vehicles = int(p("bg_vehicles", 0).value)  # background Traffic Manager traffic (X0 A13)
        self.bg_walkers = int(p("bg_walkers", 0).value)
        self.fleet = int(p("fleet", 0).value)  # mapper vehicles (X3 A22): /fleet/v<i>/lidar/points and /odom
        self.fleet_spawns = parse_spawns(p("fleet_spawns", "").value)  # "x,y,yaw;..." library frame
        weather = p("weather", "").value  # traffic.WEATHER preset, or a JSON dict of WeatherParameters fields
        self.weather = json.loads(weather) if weather.startswith("{") else weather or None
        self.command_timeout = float(p("command_timeout", 1.0).value)
        self.late_stop_after = int(p("late_stop_after", 0).value)  # 0 = off (A11)
        self.stop_decel = float(p("stop_decel_mps2", 2.4).value)  # 0.7 * 0.35 * 9.81, the wet value
        self.warmup_ticks = int(p("warmup_ticks", 20).value)
        self.max_ticks = int(p("max_ticks", 0).value)
        self.result_path = p("result_path", "").value
        self.no_rendering = bool(p("no_rendering", False).value)
        self.strict_peers = bool(p("strict_peers", False).value)
        self.wheel = B.WheelOdomSynth(int(p("wheel_odom_seed", 0).value))

        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        sensor = qos_profile_sensor_data
        mk = self.create_publisher
        self.clock_pub = mk(Clock, "/clock", reliable(1))
        self.odom_pub = mk(Odometry, "/carla/ego/ground_truth/odom", reliable(10))
        self.objects_pub = mk(TrackArray, "/carla/ground_truth/objects", reliable(10))
        self.context_pub = mk(TrafficContext, "/carla/ego/traffic_context", reliable(10))
        self.wheel_pub = mk(Odometry, "/carla/ego/wheel_odom", sensor)
        self.image_pub = mk(Image, "/carla/ego/camera/front/image", sensor)
        self.info_pub = mk(CameraInfo, "/carla/ego/camera/front/camera_info", sensor)
        self.sem_pub = mk(Image, "/carla/ego/camera/front_semantic/image", sensor)
        self.lidar_pub = mk(PointCloud2, "/carla/ego/lidar/points", sensor)
        self.radars = (
            {r.sensor_id: r for r in enabled_radars(self.sensors, self.groups)} if self.sensors else {}
        )
        sides = tuple(self.radars) if self.sensors else _SIDES  # no rig: the v1 four, as before
        self.radar_pubs = {s: mk(PointCloud2, f"/carla/ego/radar/{s}", sensor) for s in sides}
        self.imu_pub = mk(Imu, "/carla/ego/imu", sensor)
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1
        )
        self.route_pub = mk(RouteInfo, "/carla/ego/route", latched)
        self.tf = TransformBroadcaster(self)
        self.mailbox = CommandMailbox()
        self.create_subscription(VehicleCommand, "/carla/ego/command", self._on_command, reliable(1))

        specs = {s.id: s for s in load_specs(self.sensors, self.groups)} if self.sensors else {}
        cam = specs.get("camera_front")
        self.cam_info = (
            B.camera_info(
                int(cam.attributes["image_size_x"]),
                int(cam.attributes["image_size_y"]),
                float(cam.attributes["fov"]),
            )
            if cam
            else None
        )
        tx = {c.id: c.tx for c in load_rig(self.sensors).cameras} if self.sensors else {}
        self.v2_images = {}  # sensor id -> (image pub, camera_info pub or None, encoding, frame, camera_info dict)
        for sid, (stem, enc, frame, with_info) in _V2_IMAGES.items():
            if sid in specs:
                a = specs[sid].attributes
                ci = B.camera_info(
                    int(a["image_size_x"]), int(a["image_size_y"]), float(a["fov"]), tx.get(sid, 0.0)
                )
                info = mk(CameraInfo, f"/carla/ego/camera/{stem}/camera_info", sensor) if with_info else None
                self.v2_images[sid] = (
                    mk(Image, f"/carla/ego/camera/{stem}/image", sensor),
                    info,
                    enc,
                    frame,
                    ci,
                )
        self.sem_lidar_pub = (
            mk(PointCloud2, "/carla/ego/lidar_semantic/points", sensor) if "lidar_semantic" in specs else None
        )
        self.fleet_pubs = [
            (
                mk(PointCloud2, f"/fleet/v{i}/lidar/points", sensor),
                mk(Odometry, f"/fleet/v{i}/odom", reliable(10)),
            )
            for i in range(self.fleet)
        ]
        self.gnss_pub = mk(NavSatFix, "/carla/ego/gnss", sensor) if "gnss" in specs else None
        self.skipped: dict[str, int] = {}
        self.publish_by_sensor_ms: dict[str, list[float]] = {}  # convert + publish, per sensor per tick
        self.driver = None
        self.stats = None
        self.failed = False
        self.done = threading.Event()
        self.health = attach_health(self)

    def _on_command(self, m: VehicleCommand) -> None:
        self.mailbox.put(C.stamp_to_sec(m.header.stamp), C.command_from_msg(m))

    # --- publishing -----------------------------------------------------------------
    def publish(self, t: float) -> None:
        stamp = Time()
        C.fill_stamp(stamp, t)
        with self.health.measure(stamp):
            self._publish(t)

    def _publish(self, t: float) -> None:
        sim, obs = self.driver.sim, self.driver.obs
        ego, stamp = obs.ego, Clock()
        C.fill_stamp(stamp.clock, t)
        self.clock_pub.publish(stamp)  # first within the tick (ECC-20)

        def stamped(msg, frame_id=""):
            msg.header.stamp, msg.header.frame_id = stamp.clock, frame_id
            return msg

        odom = stamped(Odometry())
        C.fill_odometry(odom, ego, "map", "base_link")
        self.odom_pub.publish(odom)
        objs = stamped(TrackArray(), "map")
        C.fill_track_array(objs, obs.objects, Track)
        self.objects_pub.publish(objs)
        ctx = stamped(TrafficContext(), "map")
        C.fill_context(ctx, obs.context)
        self.context_pub.publish(ctx)
        wheel = stamped(Odometry(), "base_link")
        wheel.child_frame_id = "base_link"
        wheel.twist.twist.linear.x, wheel.twist.twist.linear.y = self.wheel(ego.vx, ego.vy)
        wheel.twist.twist.angular.z = ego.r
        self.wheel_pub.publish(wheel)
        tf = stamped(TransformStamped(), "map")
        tf.child_frame_id = "ground_truth_base_link"
        tf.transform.translation.x, tf.transform.translation.y = ego.x, ego.y
        C.fill_quat_from_yaw(tf.transform.rotation, ego.psi)
        self.tf.sendTransform(tf)
        self._publish_sensors(sim.last_sensor_data, stamp.clock, t, sim.last_frame)
        if self.fleet_pubs:
            self._publish_fleet(sim.last_fleet, stamp.clock)

    def _publish_fleet(self, fleet: dict, stamp) -> None:
        for i, (lidar, (x, y, yaw)) in fleet.items():
            cloud_pub, odom_pub = self.fleet_pubs[i]
            odom = Odometry()
            odom.header.stamp = stamp
            C.fill_odometry(odom, EgoState(0.0, x, y, yaw, 0.0, 0.0, 0.0), "map", f"fleet_{i}_base_link")
            odom_pub.publish(odom)
            if lidar is None:
                self.skipped[f"fleet_{i}"] = self.skipped.get(f"fleet_{i}", 0) + 1
                continue
            msg = PointCloud2()
            msg.header.stamp, msg.header.frame_id = stamp, f"fleet_{i}_lidar"
            pts = CC.lidar_to_lib(np.frombuffer(lidar.raw_data, np.float32))
            C.fill_pointcloud2(msg, pts, ("x", "y", "z", "intensity"), PointField)
            cloud_pub.publish(msg)

    @contextmanager
    def _timed(self, sid: str):
        t0 = time.perf_counter()
        yield
        self.publish_by_sensor_ms.setdefault(sid, []).append((time.perf_counter() - t0) * 1e3)

    def _publish_sensors(self, data: dict, stamp, t: float, sim_frame: int) -> None:
        for sid, datum in data.items():
            if datum is None:  # a missing sensor is skipped for this tick and counted
                self.skipped[sid] = self.skipped.get(sid, 0) + 1
        if (d := data.get("camera_front")) is not None:
            with self._timed("camera_front"):
                rgb = B.image_bgra_to_rgb(d.raw_data, d.width, d.height)
                self.image_pub.publish(self._image(rgb, "rgb8", stamp))
                self.info_pub.publish(self._info(stamp))
        if (d := data.get("camera_front_semantic")) is not None:
            with self._timed("camera_front_semantic"):
                self.sem_pub.publish(
                    self._image(B.semantic_tags(d.raw_data, d.width, d.height), "mono8", stamp)
                )
        if (
            wedges := self._wedges("lidar", data, t, sim_frame)
        ) is not None:  # driving mode: one wedge, time = 0
            lidar_t0 = time.perf_counter()
            parts = [
                (
                    ts,
                    CC.lidar_to_lib(np.frombuffer(w.raw_data, np.float32)),
                    [w.get_point_count(c) for c in range(w.channels)],
                )
                for ts, w in wedges
            ]
            t0, pts, ring, tm = assemble_sweep(parts)
            rec = np.empty(len(pts), LIDAR_DTYPE)
            rec["x"], rec["y"], rec["z"], rec["intensity"] = pts.T
            rec["ring"], rec["time"] = ring, tm
            msg = PointCloud2()
            msg.header.stamp, msg.header.frame_id = stamp, "lidar_top"
            if t0 != t:  # capture mode: the sweep carries its first wedge's stamp
                C.fill_stamp(msg.header.stamp, t0)
            C.fill_pointcloud2_structured(msg, rec, PointField)
            self.lidar_pub.publish(msg)
            self.publish_by_sensor_ms.setdefault("lidar", []).append((time.perf_counter() - lidar_t0) * 1e3)
        for sid, (pub, info_pub, enc, frame, ci) in self.v2_images.items():
            if (d := data.get(sid)) is not None:
                with self._timed(sid):
                    pub.publish(self._image(_V2_CONVERT[enc](d), enc, stamp, frame))
                    if info_pub is not None:
                        info_pub.publish(self._info(stamp, ci, frame))
        if (
            self.sem_lidar_pub is not None
            and (wedges := self._wedges("lidar_semantic", data, t, sim_frame)) is not None
        ):
            sem_t0 = time.perf_counter()
            raw = np.frombuffer(b"".join(w.raw_data for _, w in wedges), _SEMANTIC_RAW)
            rec = np.empty(len(raw), _SEMANTIC_OUT)
            rec["x"], rec["y"], rec["z"] = raw["x"], -raw["y"], raw["z"]  # ECC-08: y -> -y
            rec["tag"], rec["index"] = raw["tag"], raw["index"]
            msg = PointCloud2()
            msg.header.stamp, msg.header.frame_id = stamp, "lidar_top"
            if wedges[0][0] != t:
                C.fill_stamp(msg.header.stamp, wedges[0][0])
            C.fill_pointcloud2_structured(msg, rec, PointField)
            self.sem_lidar_pub.publish(msg)
            self.publish_by_sensor_ms.setdefault("lidar_semantic", []).append(
                (time.perf_counter() - sem_t0) * 1e3
            )
        if self.gnss_pub is not None and (d := data.get("gnss")) is not None:
            with self._timed("gnss"):
                msg = NavSatFix()
                msg.header.stamp, msg.header.frame_id = stamp, "gnss"
                msg.status.status, msg.status.service = NavSatStatus.STATUS_FIX, NavSatStatus.SERVICE_GPS
                msg.latitude, msg.longitude, msg.altitude = (
                    float(d.latitude),
                    float(d.longitude),
                    float(d.altitude),
                )
                self.gnss_pub.publish(msg)
        for side, pub in self.radar_pubs.items():
            if (d := data.get(f"radar_{side}")) is not None and side in self.radars:
                with self._timed(f"radar_{side}"):
                    dets = CC.radar_to_lib(np.frombuffer(d.raw_data, np.float32), side)
                    msg = PointCloud2()
                    msg.header.stamp, msg.header.frame_id = stamp, "base_link"  # x, y, z are in base_link
                    C.fill_pointcloud2(
                        msg, B.radar_points(dets, self.radars[side]), _RADAR_FIELDS, PointField
                    )
                    pub.publish(msg)
        if samples := data.get("imu"):  # ECC-07: one message per sample, stamps interpolated
            imu_t0 = time.perf_counter()
            # capture mode (200 Hz): each sample's own frame, anchored on the sim frame; driving mode: interpolated
            stamps = (
                [t - (sim_frame - x.frame) * self.world_dt for x in samples]
                if self.n_wedges > 1
                else B.imu_stamps(t, len(samples))
            )
            for sample, ts in zip(samples, stamps):
                a, g = CC.imu_to_lib(sample.accelerometer, sample.gyroscope)
                msg = Imu()
                C.fill_stamp(msg.header.stamp, ts)
                msg.header.frame_id = "imu"
                msg.orientation_covariance[0] = -1.0  # no orientation estimate
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(
                    float, a
                )
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, g)
                self.imu_pub.publish(msg)
            self.publish_by_sensor_ms.setdefault("imu", []).append((time.perf_counter() - imu_t0) * 1e3)

    def _wedges(self, sid: str, data: dict, t: float, sim_frame: int) -> list[tuple[float, object]] | None:
        """(stamp, datum) per LiDAR wedge; None when the sensor has no datum or, in capture mode, the wedge set is
        incomplete (wrong count or frames not consecutive): publishing it would give a wrong angular span (counted)."""
        d = data.get(sid)
        if d is None or not isinstance(d, list):
            return None if d is None else [(t, d)]
        if len(d) != self.n_wedges or any(b.frame - a.frame != 1 for a, b in pairwise(d)):
            self.skipped[sid] = self.skipped.get(sid, 0) + 1
            return None
        return [
            (t - (sim_frame - w.frame) * self.world_dt, w) for w in d
        ]  # sim-frame anchored: a gap stays a gap

    @staticmethod
    def _image(arr: np.ndarray, encoding: str, stamp, frame: str = "camera_front_optical") -> Image:
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp, frame
        msg.height, msg.width, msg.encoding = arr.shape[0], arr.shape[1], encoding
        msg.is_bigendian, msg.step, msg.data = (
            0,
            arr.shape[1] * (arr.shape[2] if arr.ndim == 3 else 1) * arr.itemsize,
            array.array("B", arr.tobytes()),  # rclpy's uint8[] setter is fast only for array.array
        )
        return msg

    def _info(self, stamp, ci=None, frame: str = "camera_front_optical") -> CameraInfo:
        ci, msg = ci or self.cam_info, CameraInfo()
        msg.header.stamp, msg.header.frame_id = stamp, frame
        msg.width, msg.height, msg.distortion_model = ci["width"], ci["height"], ci["distortion_model"]
        msg.d, msg.k, msg.r, msg.p = ci["d"], ci["k"], ci["r"], ci["p"]
        return msg

    # --- run ------------------------------------------------------------------------------
    def _peers_ready(self) -> bool:
        ok = bool(self.clock_pub.get_subscription_count() and self.count_publishers("/carla/ego/command"))
        if self.strict_peers:  # mpc_node and policy_node matched, so tick 0 is neither dropped nor late
            ok = ok and all(
                pub.get_subscription_count()
                for pub in (self.route_pub, self.odom_pub, self.objects_pub, self.context_pub)
            )
            ok = (
                ok
                and self.count_publishers("/autonomy/policy_action")
                and self.count_subscribers("/autonomy/features")
            )
        return ok

    def _wait_for_peers(self) -> None:
        end = time.monotonic() + PEER_WAIT_S
        while time.monotonic() < end:
            if self._peers_ready():
                time.sleep(PEER_SETTLE_S)
                return
            time.sleep(0.05)
        self.get_logger().warning("no /clock subscriber or command publisher found; ticking anyway")

    def _scenario(self):
        routes = self.routes or str(Path(self.sensors).parents[1] / "scenarios/carla_routes.yaml")
        sc = make_scenario(self.scenario_name, self.seed)
        return carla_scenario(
            sc, self.scenario_name, self.seed, self.town or None, Path(routes), fallback=True
        )

    def run(self) -> None:
        sim = None
        try:
            sc = self._scenario()
            sim = CarlaSim(
                CarlaSimConfig(
                    town=sc.carla_route["town"],
                    quality=self.quality,
                    sensors=Path(self.sensors) if self.sensors else None,
                    sensor_groups=self.groups,
                    seed=self.seed,
                    world_dt=self.world_dt,
                    no_rendering=self.no_rendering,
                    n_bg_vehicles=self.bg_vehicles,
                    n_bg_walkers=self.bg_walkers,
                    n_fleet=self.fleet,
                    fleet_spawns=tuple(self.fleet_spawns),
                    weather=self.weather,
                )
            )
            self.driver = B.EpisodeDriver(sim, sc)  # resets the sim (settle ticks, spawn) in this thread
            route = RouteInfo()
            C.fill_route(route, self.driver.route)
            self.route_pub.publish(route)
            self._wait_for_peers()
            loop = TickLoop(
                self.driver.step,
                self.publish,
                self.mailbox,
                self.command_timeout,
                self.warmup_ticks,
                late_stop_after=self.late_stop_after,
                stop=lambda last: bridge_stop(
                    last, self.driver.obs.ego.vx, self.stop_decel, DT, FallbackConfig()
                ),
            )
            self.stats = loop.run(self.max_ticks or None)
            self._write_result()
        except Exception:  # noqa: BLE001 - architecture.md section 8: a CARLA RPC failure ends the run non-zero
            self.get_logger().error(traceback.format_exc())
            self.failed = True
        finally:
            if sim is not None:
                sim.close()  # restores asynchronous mode and destroys our actors
            self.done.set()

    def _write_result(self) -> None:
        summary = self.driver.summary(self.scenario_name, self.seed) | {
            "tick_stats": asdict(self.stats),
            "phase_summary": {
                "phases": {k: p50_p99(getattr(self.stats, f"{k}_ms")) for k in ("step", "publish", "wait")},
                "publish_by_sensor": {k: p50_p99(v) for k, v in self.publish_by_sensor_ms.items()},
            },
            "skipped_sensor_frames": self.skipped,
        }
        self.get_logger().info(f"episode end: {summary}")
        if self.result_path:
            Path(self.result_path).write_text(json.dumps(summary, indent=2))


def main() -> None:
    rclpy.init()
    node = CarlaBridge()
    threading.Thread(target=node.run, daemon=True).start()
    try:
        while rclpy.ok() and not node.done.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(1 if node.failed else 0)
