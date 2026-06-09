from __future__ import annotations

from pathlib import Path
from PIL import Image
import shutil

ROOT = Path(__file__).resolve().parents[1]
CLASS_TO_ID = {"pothole": 0, "crack": 1, "damaged_surface": 2}
DEMO_ANNOTATIONS = {
    "demo_pothole_01.jpg": [("pothole", (528, 215, 654, 312)), ("crack", (650, 335, 865, 415))],
    "demo_crack_02.jpg": [("pothole", (176, 247, 270, 337)), ("pothole", (523, 187, 616, 267))],
    "demo_high_risk_03.jpg": [("crack", (146, 394, 381, 443)), ("pothole", (612, 190, 760, 290)), ("pothole", (580, 324, 708, 392)), ("crack", (515, 335, 723, 424))],
    "demo_multiple_damage_05.jpg": [("pothole", (180, 312, 380, 405)), ("pothole", (155, 405, 332, 470)), ("damaged_surface", (232, 342, 384, 434)), ("damaged_surface", (258, 454, 382, 505))],
    "demo_moderate_damage_06.jpg": [("crack", (372, 199, 695, 281)), ("pothole", (638, 307, 820, 367))],
}


def yolo_line(cls_id: int, box: tuple[int, int, int, int], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def main():
    img_out = ROOT / "data" / "demo_dataset" / "images" / "train"
    lab_out = ROOT / "data" / "demo_dataset" / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    added = 0
    for name, anns in DEMO_ANNOTATIONS.items():
        src = ROOT / "sample_images" / name
        if not src.exists():
            print(f"Bulunamadı: {src}")
            continue
        image = Image.open(src).convert("RGB")
        w, h = image.size
        shutil.copy2(src, img_out / name)
        lines = [yolo_line(CLASS_TO_ID[label], box, w, h) for label, box in anns]
        (lab_out / name.replace(".jpg", ".txt")).write_text("\n".join(lines), encoding="utf-8")
        added += 1

    print(f"Demo örnekleri train setine eklendi: {added} görsel")
    print("Artık modeli yeniden eğitin:")
    print("python scripts/train_yolo.py --epochs 50 --batch 8 --imgsz 640 --copy-best")


if __name__ == "__main__":
    main()
