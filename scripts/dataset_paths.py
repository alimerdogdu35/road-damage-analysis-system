from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return len([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}])


def resolve_dataset_yaml(data_yaml: str | Path) -> Path:
    """
    Ultralytics bazen relative path değerlerini kendi global datasets_dir ayarına göre çözebiliyor.
    Bu fonksiyon data yaml içindeki `path` değerini proje köküne göre mutlak path'e çevirir
    ve geçici, güvenli bir yaml üretir.
    """
    data_yaml = Path(data_yaml).expanduser()
    if not data_yaml.is_absolute():
        data_yaml = (PROJECT_ROOT / data_yaml).resolve()

    if not data_yaml.exists():
        raise FileNotFoundError(f"Data yaml bulunamadı: {data_yaml}")

    data: Dict[str, Any] = yaml.safe_load(data_yaml.read_text(encoding='utf-8')) or {}
    raw_path = Path(str(data.get('path', ''))).expanduser()

    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend([
            (PROJECT_ROOT / raw_path).resolve(),
            (data_yaml.parent / raw_path).resolve(),
        ])

    # Eski yangın/duman projesinden kalmış hatalı mutlak path varsa otomatik düzelt.
    fallback_v4 = (PROJECT_ROOT / 'data' / 'road_damage_v4').resolve()
    if fallback_v4.exists():
        candidates.append(fallback_v4)

    dataset_root = next((c for c in candidates if c.exists()), candidates[0])
    data['path'] = str(dataset_root)

    # Split path'lerini standartlaştır.
    data.setdefault('train', 'images/train')
    data.setdefault('val', 'images/val')
    data.setdefault('names', {0: 'road_damage'})

    train_images = dataset_root / str(data['train'])
    val_images = dataset_root / str(data['val'])
    if not train_images.exists() or not val_images.exists() or _count_files(train_images) == 0 or _count_files(val_images) == 0:
        # V4 veri seti yoksa yeniden üretmeyi dene.
        try:
            import importlib.util
            generator_path = PROJECT_ROOT / 'scripts' / 'prepare_v4_dataset.py'
            if generator_path.exists():
                spec = importlib.util.spec_from_file_location('prepare_v4_dataset', generator_path)
                mod = importlib.util.module_from_spec(spec)
                assert spec and spec.loader
                spec.loader.exec_module(mod)
                mod.build_dataset()
        except Exception as exc:
            print(f"Uyarı: V4 veri seti otomatik üretilemedi: {exc}")

    # Üretimden sonra tekrar kontrol et.
    train_images = dataset_root / str(data['train'])
    val_images = dataset_root / str(data['val'])
    missing = []
    if not train_images.exists() or _count_files(train_images) == 0:
        missing.append(str(train_images))
    if not val_images.exists() or _count_files(val_images) == 0:
        missing.append(str(val_images))
    if missing:
        raise FileNotFoundError('Dataset görselleri bulunamadı: ' + ', '.join(missing))

    out_dir = PROJECT_ROOT / 'outputs'
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = out_dir / 'resolved_road_damage_v4.yaml'
    resolved_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')

    print('Dataset yaml çözümlendi:')
    print(f'  Orijinal yaml : {data_yaml}')
    print(f'  Dataset kökü  : {dataset_root}')
    print(f'  Train görsel  : {_count_files(train_images)}')
    print(f'  Val görsel    : {_count_files(val_images)}')
    print(f'  Kullanılan yaml: {resolved_yaml}')
    return resolved_yaml
