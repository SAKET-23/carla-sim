import dataclasses

import numpy as np

from hybrid_av.scenarios import cut_in, load_config, occluded_pedestrian, stopped_vehicle
from hybrid_av.sim.base import Scenario

_BASES = {"occluded_pedestrian": occluded_pedestrian, "cut_in": cut_in, "stopped_vehicle": stopped_vehicle}


def build(seed: int, c: dict) -> Scenario:
    rng = np.random.default_rng(seed)
    base = c["bases"][int(rng.integers(len(c["bases"])))]
    sun, fog = (float(rng.uniform(*c[k])) for k in ("sun_altitude_deg", "fog_density"))
    scn = _BASES[base].build(seed, load_config(base, None))
    return dataclasses.replace(
        scn, name="night_fog", weather=f"night_fog sun={sun:.1f} fog={fog:.1f} base={base}"
    )
