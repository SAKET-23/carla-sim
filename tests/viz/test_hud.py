from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.viz.hud import draw_hud, font, layout, strings

GOLDEN = Path(__file__).parents[1] / "fixtures" / "x7_hud_golden.png"
SIZE = (640, 360)


def _sup(state, cause, tor, hazard=False):
    return SupervisorOutput(state, cause, tor, 1.0, 1.0, "in_lane_stop" if hazard else "", hazard)


def _crop_matches(frame, text, color, xy):
    ref = Image.new("RGB", SIZE)
    ImageDraw.Draw(ref).text(xy, text, fill=color, font=font(SIZE[1]))
    box = ref.getbbox()
    assert box is not None
    return ImageChops.difference(frame.crop(box), ref.crop(box)).getbbox() is None


def test_hud_frame_golden():
    sup = _sup("TOR", "camera_lost", 7.3)
    frame = draw_hud(Image.new("RGB", SIZE), sup, "FOLLOW", False)
    pos = layout(*SIZE)
    drawn = strings(sup, "FOLLOW", False)
    assert [drawn[k][0] for k in ("state", "tor", "cause", "behavior")] == [
        "TOR",
        "7.3",
        "camera_lost",
        "FOLLOW",
    ]
    for key, (text, color) in drawn.items():
        assert _crop_matches(frame, text, color, pos[key]), key
    assert ImageChops.difference(frame, Image.open(GOLDEN).convert("RGB")).getbbox() is None


def test_hud_mrm_hazard_and_aeb():
    sup = _sup("MRM", "camera_lost", 0.0, hazard=True)
    pos = layout(*SIZE)
    on = draw_hud(Image.new("RGB", SIZE), sup, "FOLLOW", True)
    off = draw_hud(Image.new("RGB", SIZE), sup, "FOLLOW", False)
    assert _crop_matches(on, "HAZARD", (255, 140, 0), pos["hazard"])
    assert _crop_matches(on, "AEB", (255, 80, 80), pos["aeb"])
    assert not _crop_matches(off, "AEB", (255, 80, 80), pos["aeb"])
    assert "tor" not in strings(sup, "FOLLOW", True)
