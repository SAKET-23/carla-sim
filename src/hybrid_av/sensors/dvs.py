"""Event camera frame accumulation (vision-1 V1-T8)."""

import numpy as np


def events_to_frame(events: np.ndarray, hw: tuple[int, int], window_s: float) -> np.ndarray:
    """events (N, 4) x, y, t, pol -> (H, W, 2) float32 counts (positive, negative) for t >= t_max - window_s."""
    frame = np.zeros((*hw, 2), np.float32)
    if len(events) == 0:
        return frame
    ev = events[events[:, 2] >= events[:, 2].max() - window_s]
    np.add.at(frame, (ev[:, 1].astype(int), ev[:, 0].astype(int), (ev[:, 3] <= 0).astype(int)), 1.0)
    return frame
