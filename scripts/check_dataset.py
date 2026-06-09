from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "data" / "road_damage_v4"

def count(split, kind):
    p = ROOT / kind / split
    return len([x for x in p.glob("*") if x.is_file()]) if p.exists() else 0

for split in ["train", "val"]:
    print(f"{split:5s} images: {count(split, 'images')}")
    print(f"{split:5s} labels: {count(split, 'labels')}")
print(f"Dataset path: {ROOT}")
print("Class: 0 road_damage")
