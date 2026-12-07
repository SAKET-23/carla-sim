"""Supervisor HUD for scenario videos (X7 A10): state, TOR countdown, cause, behaviour, hazard and AEB flags."""

from PIL import Image, ImageDraw, ImageFont

from hybrid_av.safety.supervisor import SupervisorOutput

COLORS = {"NOMINAL": (80, 220, 100), "DEGRADED": (255, 200, 60), "TOR": (255, 200, 60)}
RED, ORANGE, WHITE = (255, 80, 80), (255, 140, 0), (255, 255, 255)


def font(h: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=max(10, h // 14))


def layout(w: int, h: int) -> dict[str, tuple[int, int]]:
    """Top-left corner of each text string; fixed so the golden test can re-render them."""
    m, row = h // 36, h // 12
    return {"state": (m, m), "tor": (w // 3, m), "cause": (m, m + row), "behavior": (m, m + 2 * row),
            "hazard": (w - w // 4, m), "aeb": (w - w // 4, m + row)}  # fmt: skip


def strings(sup: SupervisorOutput, behavior: str, aeb: bool) -> dict[str, tuple[str, tuple[int, int, int]]]:
    out = {"state": (sup.state, COLORS.get(sup.state, RED)), "cause": (sup.cause or "-", WHITE),
           "behavior": (behavior, WHITE)}  # fmt: skip
    if sup.state == "TOR":
        out["tor"] = (f"{sup.tor_remaining:.1f}", COLORS["TOR"])
    if sup.hazard_lights:
        out["hazard"] = ("HAZARD", ORANGE)
    if aeb:
        out["aeb"] = ("AEB", RED)
    return out


def draw_hud(img: Image.Image, sup: SupervisorOutput, behavior: str, aeb: bool) -> Image.Image:
    img = img.convert("RGB")
    d, pos, f = ImageDraw.Draw(img), layout(*img.size), font(img.height)
    for key, (text, color) in strings(sup, behavior, aeb).items():
        d.text(pos[key], text, fill=color, font=f)
    return img
