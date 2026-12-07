"""Parked cars and other static vehicles are map meshes, not actors: world.get_actors() never lists them, so without
this they count as false positives and go unlabelled in the detection dataset."""

import dataclasses
import logging

from hybrid_av.sim.carla_backend import convert
from hybrid_av.types import ObjectClass, ObjectState

log = logging.getLogger(__name__)
# Same convention as CARLA_ACTOR_TO_CLASS: trucks and buses are TRUCK (train as Car), two-wheelers are CYCLIST.
STATIC_LABEL_CLASS = {
    "Car": ObjectClass.CAR,
    "Truck": ObjectClass.TRUCK,
    "Bus": ObjectClass.TRUCK,
    "Motorcycle": ObjectClass.CYCLIST,
    "Bicycle": ObjectClass.CYCLIST,
}


def static_vehicle_boxes(world) -> list[tuple[int, ObjectClass, object]]:
    """(id, class, world-frame bounding box) of every static vehicle mesh; id is negative so it never meets an actor id.
    Query once per world load (they never move). A label name this CARLA lacks is skipped with a warning."""
    import carla

    out = []
    for name, cls in STATIC_LABEL_CLASS.items():
        label = getattr(
            carla.CityObjectLabel, name, None
        )  # ECC-42: names from the 0.9.16 docs, unchecked on a server
        if label is None:
            log.warning("CityObjectLabel.%s missing: static %s boxes skipped", name, name)
            continue
        out += [(~o.id, cls, o.bounding_box) for o in world.get_environment_objects(label)]
    return out


def static_objects(world) -> list[ObjectState]:
    """The static vehicles as ObjectState (world frame, zero velocity), like `CarlaSim._object` gives actors."""
    import carla

    zero = carla.Vector3D()
    # an environment-object box is already world frame: it plays the actor transform (location, rotation), no offset
    return [
        dataclasses.replace(convert.object_from_actor(i, "", b, b.extent, zero, zero), cls=cls)
        for i, cls, b in static_vehicle_boxes(world)
    ]
