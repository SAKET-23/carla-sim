"""Road-surface wetness cue: specular streaks and darkening over the road pixels ahead of the car."""

import numpy as np

W_SPEC, W_DARK, V_DRY_REF = 0.7, 0.3, 0.45  # initial values, to be set from the B9 frames
SPEC_MARGIN = 0.15  # V above the road median that counts as specular
SPEC_SCALE = 0.025  # specular fraction at which that term reaches 1 - 1/e
MIN_PIXELS = 2000


def road_wetness(
    rgb: np.ndarray, road_mask: np.ndarray, roi: tuple[float, float] = (0.55, 0.90)
) -> float | None:
    """0..1 over the road pixels (`road_mask` true where the segmenter says road, class id 0) in image rows `roi` (fractions of the height); None if under 2,000 of them.

    Deviation from the plan text: the specular reference is the road median, not the 95th percentile (a streak
    share of 5 % or more would then sit above the reference and the cue could not rise with it), and the
    specular fraction passes through 1 - exp(-f / SPEC_SCALE) so that 5 % streaks give a score above 0.6.
    """
    h = rgb.shape[0]
    r0, r1 = int(roi[0] * h), int(roi[1] * h)
    sel = road_mask[r0:r1].astype(bool)
    if sel.sum() < MIN_PIXELS:
        return None
    v = rgb[r0:r1][sel].max(axis=-1) / 255.0
    spec = float(np.mean(v > np.median(v) + SPEC_MARGIN))
    dark = 1 - float(v.mean()) / V_DRY_REF
    return float(np.clip(W_SPEC * (1 - np.exp(-spec / SPEC_SCALE)) + W_DARK * dark, 0, 1))
