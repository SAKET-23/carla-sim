"""Fleet mapper vehicles (X3 A22): autopilot cars with a 32-channel LiDAR whose scans and poses feed fleet_map_node.
`carla` is imported lazily. Spawn poses are library-frame (x, y, yaw rad)."""

import random
from dataclasses import dataclass

from hybrid_av.sim.carla_backend import convert
from hybrid_av.sim.carla_backend.sensors import SensorQueues

LIDAR_Z = 1.9  # m above the vehicle origin (as the ego rig); fleet_map_node's mount_z must match
_SPAWN_Z = 0.5
_LIDAR = {  # the ego rig's LiDAR at half the channels and points
    "channels": "32", "range": "100", "points_per_second": "650000", "rotation_frequency": "20",
    "upper_fov": "10", "lower_fov": "-30", "dropoff_general_rate": "0.0", "sensor_tick": "0.0",
}  # fmt: skip


def parse_spawns(s: str) -> list[tuple[float, float, float]]:
    """`x,y,yaw;x,y,yaw` -> [(x, y, yaw)]; empty string -> []."""
    out = [tuple(float(v) for v in item.split(",")) for item in s.split(";") if item.strip()]
    if any(len(t) != 3 for t in out):
        raise ValueError(f"fleet_spawns needs 'x,y,yaw;...', got {s!r}")
    return out


@dataclass
class FleetVehicle:
    vehicle: object
    queue: SensorQueues


def spawn_fleet(session, n: int, spawns, rng: random.Random) -> list[FleetVehicle]:
    """Up to `n` vehicles on `spawns` (library x, y, yaw), else on shuffled map spawn points; a blocked spawn is skipped."""
    import carla

    world = session.world
    if spawns:
        poses = [
            carla.Transform(carla.Location(x, -y, _SPAWN_Z), carla.Rotation(yaw=convert.lib_to_yaw(yaw)))
            for x, y, yaw in spawns
        ]
    else:
        poses = world.get_map().get_spawn_points()
        rng.shuffle(poses)
    bp_lib = world.get_blueprint_library()
    cars = bp_lib.filter("vehicle.*")
    fleet = []
    for pose in poses[:n]:
        car = world.try_spawn_actor(rng.choice(cars), pose)
        if car is None:
            continue
        session.actors.append(car)
        car.set_autopilot(True, session.tm.get_port())
        bp = bp_lib.find("sensor.lidar.ray_cast")
        for k, v in _LIDAR.items():
            bp.set_attribute(k, v)
        loc, yaw = convert.mount_to_carla(0.0, 0.0, LIDAR_Z, 0.0)
        lidar = world.spawn_actor(
            bp, carla.Transform(carla.Location(*loc), carla.Rotation(yaw=yaw)), attach_to=car
        )
        session.actors.append(lidar)
        queue = SensorQueues(["lidar"], multi=())
        lidar.listen(queue.callback("lidar"))
        fleet.append(FleetVehicle(car, queue))
    return fleet


def collect_fleet(fleet: list[FleetVehicle], frame: int, timeout: float, window: int) -> dict:
    """{index: (lidar datum or None, (x, y, yaw) library pose)} for one tick."""
    out = {}
    for i, f in enumerate(fleet):
        t = f.vehicle.get_transform()
        pose = (t.location.x, -t.location.y, convert.yaw_to_lib(t.rotation.yaw))
        out[i] = (f.queue.collect(frame, timeout, window)["lidar"], pose)
    return out
