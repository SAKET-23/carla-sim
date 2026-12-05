import itertools

import numpy as np

from hybrid_av.perception.wetness import road_wetness

H, W = 720, 1280


def _scene(streak=0.0, dark=0.0, seed=0):
    """Grey asphalt (V=0.45) over the lower half; `streak` of the road pixels bright, the rest `dark` darker."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 200, np.uint8)  # sky
    mask = np.zeros((H, W), np.uint8)
    mask[H // 2 :] = 1
    road = mask.astype(bool)
    img[road] = round(0.45 * 255 * (1 - dark))
    img[road & (rng.random((H, W)) < streak)] = 242
    return img, mask


def test_dry_road_scores_low_wet_road_scores_high():
    dry, mask = _scene()
    wet, _ = _scene(streak=0.05, dark=0.25)
    assert road_wetness(dry, mask) < 0.2 and road_wetness(wet, mask) > 0.6


def test_cue_ignores_pixels_outside_the_road_mask():
    img, mask = _scene(streak=0.05, dark=0.25)
    a = road_wetness(img, mask)
    img[:100, :400] = 255  # bright sky patch, outside the mask
    assert abs(road_wetness(img, mask) - a) < 1e-9


def test_too_few_road_pixels_returns_none():
    img, _ = _scene()
    mask = np.zeros((H, W), np.uint8)
    mask[500, :1000] = 1  # 1,000 road pixels, inside the ROI rows
    assert road_wetness(img, mask) is None


def test_cue_is_monotone_in_specular_fraction():
    s = [road_wetness(*_scene(streak=f)) for f in (0.0, 0.02, 0.05, 0.10)]
    assert all(b > a for a, b in itertools.pairwise(s))
