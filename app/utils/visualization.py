from __future__ import annotations

from typing import List
from PIL import Image, ImageDraw, ImageFont

from .detector import Detection

PALETTE = {
    "road_damage": (239, 68, 68),
}

TURKISH_LABELS = {
    "road_damage": "hasarlı yol",
}


def draw_detections(image: Image.Image, detections: List[Detection]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    try:
        small_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        small_font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.box
        color = PALETTE.get(det.label, (239, 68, 68))
        for offset in range(4):
            draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=color)
        text = f"{TURKISH_LABELS.get(det.label, det.label)} {det.confidence:.2f}"
        bbox = draw.textbbox((x1, y1), text, font=small_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        label_y = max(0, y1 - th - 10)
        draw.rounded_rectangle((x1, label_y, x1 + tw + 14, label_y + th + 10), radius=5, fill=color)
        draw.text((x1 + 7, label_y + 5), text, fill=(255, 255, 255), font=small_font)
    return out
