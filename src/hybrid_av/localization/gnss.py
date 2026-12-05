"""GNSS helpers: dropout masks and the inverse of CARLA's geolocation projection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

EARTH_RADIUS = 6378137.0  # CARLA's equatorial radius, m


def dropout_mask(arc_length: np.ndarray, spans: Sequence[tuple[float, float]]) -> np.ndarray:
    """True = GNSS present. A span (a, b) removes samples with a <= arc length < b."""
    arc = np.asarray(arc_length, float)
    present = np.ones(arc.shape, bool)
    for a, b in spans:
        present &= ~((arc >= a) & (arc < b))
    return present


def _merc(lat_deg: np.ndarray) -> np.ndarray:
    return np.log(np.tan((90.0 + np.asarray(lat_deg, float)) * np.pi / 360.0))


def gnss_to_map(lat, lon, alt, origin, ref_lat: float = 0.0) -> np.ndarray:
    """(lat, lon, alt) -> map-frame xyz relative to `origin` = (lat, lon, alt) of the map origin.

    CARLA's GeoLocation is a Mercator scaled by cos(ref_lat) (the OpenDRIVE geo-reference latitude, 0 in
    most towns) with y pointing south; the library flips y, so north and east are +y and +x.
    Written from CARLA's GeoLocation::Transform; checked against results/x0/geolocation_pairs.json once X0 B2 writes it.
    """
    k = EARTH_RADIUS * np.cos(np.radians(ref_lat))
    x = k * np.radians(np.asarray(lon, float) - origin[1])
    y = k * (_merc(lat) - _merc(origin[0]))
    return np.stack([x, y, np.asarray(alt, float) - origin[2]], -1)
