# Veri Seti Rehberi

## Önerilen Veri Seti Kaynakları

Final teslim için gerçek yol görüntülerinden oluşan veri seti kullanılması önerilir.

Kullanılabilecek kaynak türleri:
- Roboflow pothole / road damage veri setleri
- Kaggle pothole detection veri setleri
- Kendi çektiğiniz yol fotoğrafları
- Google Street View benzeri açık görsel kaynakları, lisans kontrolü yapılarak

## Etiketleme

Etiketleme için:
- Roboflow Annotate
- LabelImg
- CVAT

kullanılabilir.

## YOLO Formatı

Her görsel için aynı isimde `.txt` dosyası bulunur.

Örnek:

```text
0 0.512 0.641 0.180 0.090
```

Anlamı:

```text
class_id x_center y_center width height
```

Tüm koordinatlar 0-1 aralığında normalize edilir.

## Sınıflar

```text
0 pothole
1 crack
2 damaged_surface
```

## Veri Bölme

En az 200 görüntü önerilir.

```text
%80 eğitim
%20 doğrulama
```

## Önerilen Eğitim Ayarları

```bash
python scripts/train_yolo.py --data data/pothole_dataset.yaml --model yolo11n.pt --epochs 50 --imgsz 640
```
