from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "app"))
from utils.detector import RoadDamageDetector, risk_from_detections


def main():
    parser = argparse.ArgumentParser(description="V4 model hızlı test")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--image", default=None, help="Tek bir görsel yolu. Boşsa sample_images klasörü test edilir.")
    args = parser.parse_args()

    detector = RoadDamageDetector(args.model, conf=args.conf)
    image_paths = [Path(args.image)] if args.image else sorted((PROJECT_ROOT / "sample_images").glob("*"))
    image_paths = [p for p in image_paths if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

    print(f"Model modu: {detector.mode}")
    print(f"Model sınıfları: {detector.class_names}")
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        dets = detector.predict(img, image_name=p.name, allow_demo_fallback=False)
        risk = risk_from_detections(dets, img.size)
        print(f"{p.name:35s} -> raw={detector.last_info.raw_count:2d}, kept={len(dets):2d}, risk={risk['level']}, score={risk['score']}")


if __name__ == "__main__":
    main()
