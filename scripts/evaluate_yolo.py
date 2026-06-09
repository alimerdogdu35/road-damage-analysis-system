from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / 'scripts'))
from dataset_paths import resolve_dataset_yaml


def parse_args():
    parser = argparse.ArgumentParser(description='Eğitilmiş YOLO modelini doğrulama setinde değerlendir')
    parser.add_argument('--weights', default='models/best.pt', help='Eğitilmiş model dosyası')
    parser.add_argument('--data', default='data/pothole_dataset.yaml', help='YOLO data yaml yolu')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default=None, help='İsteğe bağlı: cpu, mps veya 0')
    return parser.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = PROJECT_ROOT / weights
    if not weights.exists():
        raise FileNotFoundError(f'Model bulunamadı: {weights}\nÖnce eğitim yapın veya best.pt dosyasını models/best.pt içine koyun.')

    resolved_yaml = resolve_dataset_yaml(args.data)
    model = YOLO(str(weights))
    val_kwargs = dict(data=str(resolved_yaml), imgsz=args.imgsz, split='val')
    if args.device:
        val_kwargs['device'] = args.device
    metrics = model.val(**val_kwargs)

    print('\nDeğerlendirme Özeti')
    print('------------------')
    print(f'mAP50-95      : {metrics.box.map:.4f}')
    print(f'mAP50         : {metrics.box.map50:.4f}')
    print(f'Precision ort.: {metrics.box.mp:.4f}')
    print(f'Recall ort.   : {metrics.box.mr:.4f}')


if __name__ == '__main__':
    main()
