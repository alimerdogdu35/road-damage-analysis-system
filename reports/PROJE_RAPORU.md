# Yapay Zeka Destekli Yol Çukuru ve Bozuk Yol Tespit Sistemi

## 1. Proje Başlığı

**Yapay Zeka Destekli Yol Çukuru ve Bozuk Yol Tespit Sistemi**

## 2. Problem Tanımı

Şehir içi ve şehirler arası yollarda oluşan çukur, çatlak ve bozuk yüzeyler sürüş güvenliğini azaltır, araçlarda maddi hasara yol açabilir ve yol bakım ekiplerinin iş yükünü artırır. Geleneksel denetimlerde yol hasarlarının manuel olarak tespit edilmesi zaman alıcıdır. Bu proje, yol görüntülerinden bozuk yol alanlarını otomatik olarak tespit ederek bakım önceliği oluşturmayı amaçlamaktadır.

## 3. Projenin Amacı

Bu sistemin amacı, yüklenen yol görüntüsü üzerinde:
- Yol çukurlarını,
- Yol çatlaklarını,
- Genel bozuk yüzey alanlarını

tespit etmek ve kullanıcıya görsel kutulama, risk skoru ve bakım önerisi sunmaktır.

## 4. Özgünlük Değeri

Proje, sadece tek bir nesneyi tanımak yerine yol bakım sürecine yönelik karar destek sistemi olarak tasarlanmıştır. Sistem tespit edilen bozuklukları sayar, sınıflandırır ve risk seviyesine dönüştürür. Bu yönüyle klasik nesne tespit örneklerinden farklı olarak gerçek bir belediye/kampüs bakım senaryosuna uyarlanmıştır.

## 5. Kullanılan Teknolojiler

- Python
- Streamlit
- Ultralytics YOLO
- OpenCV
- Pillow
- NumPy
- Pandas
- Matplotlib

## 6. Veri Seti

Proje için en az 200 görüntüden oluşan yol hasarı veri seti kullanılmalıdır. Veri setinde yol çukuru, çatlak ve bozuk yüzey sınıfları bulunur.

Önerilen sınıflar:

| Sınıf ID | Sınıf Adı | Açıklama |
|---:|---|---|
| 0 | pothole | Yol çukuru |
| 1 | crack | Yol çatlağı |
| 2 | damaged_surface | Genel bozuk yol yüzeyi |

Veri seti YOLO formatında hazırlanır.

## 7. Veri Bölme

Veri seti aşağıdaki gibi bölünür:

| Bölüm | Oran |
|---|---:|
| Eğitim | %80 |
| Doğrulama | %20 |

Örnek olarak 220 görüntü varsa:
- 176 görüntü eğitim
- 44 görüntü doğrulama

## 8. Model Eğitimi

Model eğitimi için YOLO modeli kullanılır. Başlangıç modeli olarak `yolo11n.pt` veya `yolov8n.pt` tercih edilebilir. Eğitim sırasında görüntü boyutu 640, epoch değeri 30-50 aralığında seçilebilir.

Örnek eğitim komutu:

```bash
python scripts/train_yolo.py --data data/pothole_dataset.yaml --model yolo11n.pt --epochs 50 --imgsz 640
```

## 9. Değerlendirme Metrikleri

Model başarısı aşağıdaki metriklerle değerlendirilir:

- **Precision:** Tespit edilen hasarların ne kadarının gerçekten hasar olduğunu gösterir.
- **Recall:** Gerçek hasarların ne kadarının model tarafından yakalandığını gösterir.
- **mAP50:** IoU 0.50 eşik değerinde ortalama başarıyı gösterir.
- **mAP50-95:** Farklı IoU eşiklerinde genel başarıyı ölçer.

Değerlendirme komutu:

```bash
python scripts/evaluate_yolo.py --weights models/best.pt --data data/pothole_dataset.yaml
```

## 10. Çıkarım Aşaması

Eğitilen model yeni yol görüntüleri üzerinde test edilir. Dashboard üzerinde kullanıcı görsel yükler ve sistem:

1. Görüntüyü modele verir.
2. Tespit edilen alanları kutu içine alır.
3. Sınıf ve güven skorunu gösterir.
4. Risk skoru üretir.
5. Bakım önerisi sunar.

## 11. Web Arayüzü

Streamlit ile geliştirilen dashboard aşağıdaki özelliklere sahiptir:

- Demo fotoğraf seçimi
- Kullanıcı görsel yükleme
- Tespit sonucunu görüntüleme
- Risk skoru
- Hasar türü sayıları
- Tespit tablosu
- Model modu gösterimi

Çalıştırma komutu:

```bash
streamlit run app/app.py
```

## 12. Sonuç

Bu proje, görüntü işleme ve derin öğrenme yöntemlerini kullanarak yol hasarlarının otomatik tespit edilmesini sağlar. Sistem, yol bakım ekiplerine hızlı ön değerlendirme ve bakım önceliklendirme açısından yardımcı olabilecek bir karar destek aracıdır.

## 13. Gelecek Geliştirmeler

- GPS konumu ile hasar haritalama
- Mobil uygulama entegrasyonu
- Video üzerinden gerçek zamanlı tespit
- Hasar alanı büyüklüğüne göre maliyet tahmini
- Farklı hava koşullarında model dayanıklılığı artırma
