from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = PROJECT_ROOT / "data" / "seed_real" / "images"
OUT_DIR = PROJECT_ROOT / "data" / "road_damage_v4"

# Tek sınıflı sadeleştirilmiş yapı: tüm çukur/çatlak/bozuk yüzey örnekleri road_damage olarak öğretilir.
# Format: filename: [(x1, y1, x2, y2), ...]
SEED_BOXES: Dict[str, List[Tuple[int, int, int, int]]] = {
    # Kullanıcının yüklediği gerçek yüksek riskli örnekler
    "yol2_high_risk.jpg": [(255, 165, 638, 372), (395, 25, 565, 90), (315, 135, 545, 220)],
    "yol3_manhole_damage.jpg": [(92, 68, 430, 305)],
    "yol4_surface_patch.jpeg": [(25, 48, 155, 128), (160, 28, 226, 88)],
    "yol5_large_surface_damage.jpg": [(95, 88, 785, 315), (245, 35, 492, 98)],

    # Proje içindeki demo görsellerden elle doğrulanmış ana hasarlı alanlar
    "demo_pothole_01.jpg": [(505, 200, 675, 330), (620, 320, 900, 430)],
    "demo_crack_02.jpg": [(160, 230, 285, 350), (505, 170, 635, 285)],
    "demo_high_risk_03.jpg": [(560, 175, 780, 305), (130, 385, 395, 455), (505, 320, 735, 440)],
    "demo_multiple_damage_05.jpg": [(145, 295, 395, 425), (140, 390, 350, 515), (230, 335, 400, 505)],
    "demo_moderate_damage_06.jpg": [(355, 185, 715, 300), (620, 290, 845, 385)],

    # Negatif örnek: hasarsız yol. Boş label dosyası üretilecek.
    "demo_clean_road_04.jpg": [],
}


def ensure_dirs() -> None:
    for split in ["train", "val"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def clip_box(box, w, h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(0, min(w - 1, int(round(x2))))
    y2 = max(0, min(h - 1, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    return (x1, y1, x2, y2)


def yolo_line(box, w, h):
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"


def save_label(path: Path, boxes, w, h) -> None:
    lines = []
    for box in boxes:
        b = clip_box(box, w, h)
        if b:
            lines.append(yolo_line(b, w, h))
    path.write_text("".join(lines), encoding="utf-8")


def transform_boxes(boxes, M, w, h):
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32).T
        trans = M @ pts
        xs, ys = trans[0], trans[1]
        b = clip_box((xs.min(), ys.min(), xs.max(), ys.max()), w, h)
        if b:
            out.append(b)
    return out


def augment_image(img: np.ndarray, boxes, rng: random.Random):
    h, w = img.shape[:2]
    out = img.copy()
    out_boxes = list(boxes)

    # Horizontal flip
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
        out_boxes = [(w - x2, y1, w - x1, y2) for (x1, y1, x2, y2) in out_boxes]

    # Küçük affine dönüşümler: farklı kamera açısı ve konumlara dayanıklılık için.
    angle = rng.uniform(-6, 6)
    scale = rng.uniform(0.94, 1.06)
    tx = rng.uniform(-0.035, 0.035) * w
    ty = rng.uniform(-0.035, 0.035) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += [tx, ty]
    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    M3 = np.vstack([M, [0, 0, 1]])
    out_boxes = transform_boxes(out_boxes, M3, w, h)

    # Renk/ışık koşulları
    alpha = rng.uniform(0.78, 1.25)  # contrast
    beta = rng.uniform(-22, 22)      # brightness
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if rng.random() < 0.35:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.78, 1.20)
        hsv[..., 2] *= rng.uniform(0.82, 1.18)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    if rng.random() < 0.25:
        noise = rng.uniform(3, 10)
        n = np.random.normal(0, noise, out.shape).astype(np.int16)
        out = np.clip(out.astype(np.int16) + n, 0, 255).astype(np.uint8)

    if rng.random() < 0.18:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    return out, out_boxes


def build_dataset(augment_per_seed: int = 44, seed: int = 42) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    ensure_dirs()

    items = []
    for filename, boxes in SEED_BOXES.items():
        src = SEED_DIR / filename
        if not src.exists():
            print(f"UYARI: seed görsel yok, atlandı: {src}")
            continue
        img = cv2.imread(str(src))
        if img is None:
            print(f"UYARI: okunamadı: {src}")
            continue
        h, w = img.shape[:2]
        # Orijinal + augmentasyonlar
        variants = [(img, boxes, "orig")]
        for i in range(augment_per_seed):
            aug_img, aug_boxes = augment_image(img, boxes, rng)
            variants.append((aug_img, aug_boxes, f"aug{i:02d}"))
        for im, bx, tag in variants:
            items.append((filename, tag, im, bx))

    rng.shuffle(items)
    val_count = max(1, int(len(items) * 0.20))
    val_idx = set(range(val_count))

    train_n = val_n = 0
    for idx, (filename, tag, img, boxes) in enumerate(items):
        split = "val" if idx in val_idx else "train"
        stem = Path(filename).stem.replace(" ", "_")
        out_name = f"{stem}_{tag}_{idx:04d}.jpg"
        img_path = OUT_DIR / "images" / split / out_name
        label_path = OUT_DIR / "labels" / split / f"{Path(out_name).stem}.txt"
        cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        h, w = img.shape[:2]
        save_label(label_path, boxes, w, h)
        if split == "train":
            train_n += 1
        else:
            val_n += 1

    print("V4 veri seti hazırlandı")
    print(f"Toplam görsel: {len(items)}")
    print(f"Train       : {train_n}")
    print(f"Validation  : {val_n}")
    print(f"Klasör      : {OUT_DIR}")


if __name__ == "__main__":
    build_dataset()
