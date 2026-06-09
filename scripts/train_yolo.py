from __future__ import annotations

import argparse
from pathlib import Path
import sys
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / 'scripts'))
from dataset_paths import resolve_dataset_yaml

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO Yol Hasarı Eğitimi - Geliştirilmiş')
    parser.add_argument('--data', default='data/road_damage_v4.yaml')
    parser.add_argument('--model', default='yolo11s.pt')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default=None)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--name', default='road_damage_v5_colab')
    parser.add_argument('--copy-best', action='store_true')
    return parser.parse_args()

def main():
    args = parse_args()
    resolved_yaml = resolve_dataset_yaml(args.data)

    model = YOLO(args.model)

    train_kwargs = dict(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(PROJECT_ROOT / 'runs' / 'detect'),
        name=args.name,
        patience=50,
        seed=42,
        degrees=10,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.2,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        cache=True,
        amp=True,
        workers=args.workers,
        plots=True,
        exist_ok=True
    )

    if args.device:
        train_kwargs['device'] = args.device

    model.train(**train_kwargs)

if __name__ == '__main__':
    main()
