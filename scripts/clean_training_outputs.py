from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = PROJECT_ROOT / "runs"
OUTPUTS = PROJECT_ROOT / "outputs"

for path in [RUNS, OUTPUTS]:
    if path.exists():
        print(f"Siliniyor: {path}")
        shutil.rmtree(path)
    else:
        print(f"Yok: {path}")

print("Temizlik tamamlandı. Disk alanı açıldıktan sonra eğitimi yeniden başlatabilirsiniz.")
