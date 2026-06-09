from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "app"))

from utils.detector import RoadDamageDetector, risk_from_detections
from utils.visualization import draw_detections


def parse_args():
    parser = argparse.ArgumentParser(description="Tek görsel üzerinde yol hasarı tespiti")
    parser.add_argument("--image", required=True, help="Test görseli yolu")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", default="outputs/prediction.jpg")
    return parser.parse_args()


def main():
    args = parse_args()
    image = Image.open(args.image).convert("RGB")

    detector = RoadDamageDetector(model_path=args.weights, conf=args.conf)
    detections = detector.predict(image)
    risk = risk_from_detections(detections)
    annotated = draw_detections(image, detections)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output)

    print(f"Çalışma modu: {detector.mode}")
    print(f"Tespit sayısı: {risk['total']}")
    print(f"Risk seviyesi: {risk['level']}")
    print(f"Risk skoru: {risk['score']}/100")
    print(f"Çıktı kaydedildi: {output}")


if __name__ == "__main__":
    main()
