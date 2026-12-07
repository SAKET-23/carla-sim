"""TrackArray -> PredictedObjectArray (pure core, no rclpy)."""

import copy

from hybrid_av.prediction.blend import PredictionConfig, predict_objects
from hybrid_av_nodes import convert as C


def predictions_for(tracks, out, factory, cfg: PredictionConfig | None = None, graph=None) -> None:
    """Fill `out` from a TrackArray message; the stamp is the track time, not the publish time."""
    out.header.stamp, out.header.frame_id = copy.copy(tracks.header.stamp), "map"
    details = C.details_from_track_array(tracks)
    C.fill_predictions(out, predict_objects(details, graph, cfg or PredictionConfig()), factory)
