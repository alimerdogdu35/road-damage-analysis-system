from __future__ import annotations

"""
Bu script, yalnızca dashboard ve eğitim akışını test etmek için sentetik yol/çukur görüntüleri üretir.
Gerçek final için Roboflow/Kaggle gibi kaynaklardan gerçek yol hasarı verisi kullanmanız önerilir.
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo_dataset"


def yolo_box(x1, y1, x2, y2, w, h):
    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return xc, yc, bw, bh


def make_image(idx: int, split: str):
    w, h = 960, 540
    bg = Image.new("RGB", (w, h), (82, 86, 88))
    draw = ImageDraw.Draw(bg)

    # Ufuk/arka plan
    horizon = random.randint(90, 160)
    draw.rectangle((0, 0, w, horizon), fill=(140, 168, 190))
    draw.rectangle((0, horizon, w, h), fill=(76 + random.randint(-8, 8), 78 + random.randint(-8, 8), 80 + random.randint(-8, 8)))

    # Yol perspektif çizgileri
    lane_color = (185, 185, 170)
    for offset in [-180, 0, 180]:
        draw.line((w // 2 + offset // 4, horizon, w // 2 + offset, h), fill=lane_color, width=2)

    # Gürültü
    arr = np.array(bg).astype(np.int16)
    noise = np.random.normal(0, 8, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    bg = Image.fromarray(arr)
    draw = ImageDraw.Draw(bg)

    labels = []
    object_count = random.randint(1, 4)

    for _ in range(object_count):
        cls = random.choices([0, 1, 2], weights=[0.62, 0.25, 0.13])[0]
        cx = random.randint(140, w - 140)
        cy = random.randint(horizon + 80, h - 70)

        if cls == 0:  # pothole
            rw = random.randint(60, 180)
            rh = random.randint(25, 85)
            x1, y1 = max(0, cx - rw // 2), max(0, cy - rh // 2)
            x2, y2 = min(w - 1, cx + rw // 2), min(h - 1, cy + rh // 2)

            color = (18 + random.randint(0, 25), 18 + random.randint(0, 25), 18 + random.randint(0, 25))
            draw.ellipse((x1, y1, x2, y2), fill=color, outline=(35, 35, 35), width=3)
            # İç doku
            for _ in range(random.randint(2, 5)):
                dx = random.randint(x1, x2)
                dy = random.randint(y1, y2)
                rr = random.randint(4, 16)
                draw.ellipse((dx-rr, dy-rr//2, dx+rr, dy+rr//2), fill=(8, 8, 8))
        elif cls == 1:  # crack
            length = random.randint(120, 300)
            x1, y1 = max(0, cx - length // 2), cy
            x2, y2 = min(w - 1, cx + length // 2), cy + random.randint(-10, 12)
            points = []
            for i in range(8):
                t = i / 7
                px = int(x1 + (x2 - x1) * t)
                py = int(y1 + (y2 - y1) * t + random.randint(-18, 18))
                points.append((px, py))
            draw.line(points, fill=(18, 18, 18), width=random.randint(3, 7))
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            x1, y1, x2, y2 = min(xs), min(ys)-8, max(xs), max(ys)+8
        else:  # damaged_surface
            rw = random.randint(110, 240)
            rh = random.randint(50, 110)
            x1, y1 = max(0, cx - rw // 2), max(0, cy - rh // 2)
            x2, y2 = min(w - 1, cx + rw // 2), min(h - 1, cy + rh // 2)
            poly = [
                (x1 + random.randint(0, 30), y1 + random.randint(0, 20)),
                (x2 - random.randint(0, 30), y1 + random.randint(0, 20)),
                (x2 - random.randint(0, 30), y2 - random.randint(0, 20)),
                (x1 + random.randint(0, 30), y2 - random.randint(0, 20)),
            ]
            draw.polygon(poly, fill=(45, 47, 48), outline=(35, 35, 35))
            for _ in range(6):
                px = random.randint(x1, x2)
                py = random.randint(y1, y2)
                draw.point((px, py), fill=(20, 20, 20))

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        xc, yc, bw, bh = yolo_box(x1, y1, x2, y2, w, h)
        labels.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    bg = bg.filter(ImageFilter.GaussianBlur(radius=random.choice([0, 0, 0.4])))

    img_dir = OUT / "images" / split
    lab_dir = OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f"synthetic_road_{idx:04d}.jpg"
    lab_path = lab_dir / f"synthetic_road_{idx:04d}.txt"
    bg.save(img_path, quality=88)
    lab_path.write_text("\n".join(labels), encoding="utf-8")


def main():
    for split in ["train", "val"]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    for i in range(1, 177):
        make_image(i, "train")
    for i in range(177, 221):
        make_image(i, "val")

    print("Sentetik demo dataset üretildi:")
    print(OUT)
    print("Train: 176 görsel, Val: 44 görsel")


if __name__ == "__main__":
    main()
