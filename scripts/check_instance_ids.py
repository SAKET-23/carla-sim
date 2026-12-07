"""Check that the CARLA instance camera's G + 256 B id equals the actor id (pod use, X5 B1). Needs a server.

check_instance_ids.py [--host H --port P]: spawns the ego, 3 vehicles and an instance camera, prints the actor ids,
the instance ids seen and `ids_match`. If they differ the thermal node falls back to every vehicle moving.
"""

import argparse
import queue

import numpy as np


def ids_match(actor_ids: set[int], instance_ids: set[int]) -> bool:
    return set(actor_ids) <= set(instance_ids)


def main(argv=None) -> int:
    import carla

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args(argv)
    client = carla.Client(a.host, a.port)
    client.set_timeout(20.0)
    world = client.get_world()
    bl = world.get_blueprint_library()
    actors, sp = [], world.get_map().get_spawn_points()
    try:
        cars = [world.try_spawn_actor(bl.filter("vehicle.*")[i], sp[i]) for i in range(4)]
        cars = [c for c in cars if c]
        actors += cars
        bp = bl.find("sensor.camera.instance_segmentation")
        bp.set_attribute("image_size_x", "1280")
        bp.set_attribute("image_size_y", "720")
        ego = cars[0]
        cam = world.spawn_actor(bp, carla.Transform(carla.Location(1.5, 0, 1.6)), attach_to=ego)
        actors.append(cam)
        q: queue.Queue = queue.Queue()
        cam.listen(q.put)
        for _ in range(5):
            world.wait_for_tick()
        img = q.get(timeout=10.0)
        raw = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)
        seen = set(np.unique(raw[..., 1].astype(int) + 256 * raw[..., 0].astype(int)).tolist())
        ids = {c.id for c in cars}
        print("actor ids", sorted(ids), "instance ids", sorted(seen), "ids_match", ids_match(ids, seen))
        return 0
    finally:
        for x in actors:
            x.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
