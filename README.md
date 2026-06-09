# 🛣️ Yapay Zeka Destekli Yol Hasarı Analiz Sistemi

Bu proje, yol görüntülerinde bulunan çukur, asfalt bozulması, çatlak ve yüzey deformasyonlarını tespit etmek amacıyla geliştirilmiş YOLO tabanlı bir bilgisayarlı görü sistemidir.

Sistem, yüklenen yol fotoğraflarını analiz ederek hasarlı bölgeleri belirler, risk seviyesi oluşturur ve kullanıcıya görsel bir dashboard üzerinden sonuçları sunar.

---

# 🎯 Proje Amacı

Karayolları, belediyeler, kampüs yönetimleri ve özel bakım ekiplerinin yol hasarlarını daha hızlı tespit ederek bakım süreçlerini önceliklendirmesine yardımcı olmak.

---

# 🚀 Özellikler

- YOLO11 tabanlı yol hasarı tespiti
- Streamlit dashboard arayüzü
- Gerçek zamanlı görsel analiz
- Risk skorlama sistemi
- Hasarlı alan oranı hesaplama
- CSV rapor çıktısı
- Gürültü temizleme (post-process)
- Demo ve gerçek model modu desteği

---

# 🧠 Kullanılan Teknolojiler

- Python
- Ultralytics YOLO
- Streamlit
- OpenCV
- NumPy
- Pandas
- Pillow
- Matplotlib

---

# 📁 Proje Yapısı

```text
project/
│
├── app/
│   ├── app.py
│   └── utils/
│       ├── detector.py
│       └── visualization.py
│
├── data/
│   └── road_damage_dataset/
│
├── models/
│   └── best.pt
│
├── sample_images/
│
├── scripts/
│   ├── train_yolo.py
│   ├── check_dataset.py
│   ├── smoke_test_model.py
│   └── clean_training_outputs.py
│
├── requirements.txt
└── README.md
```

---

# ⚙️ Kurulum

Depoyu klonlayın:

```bash
git clone <repo-url>
cd project
```

Gerekli paketleri yükleyin:

```bash
pip install -r requirements.txt
```

---

# ▶️ Dashboard Çalıştırma

```bash
streamlit run app/app.py
```

Tarayıcıda açılan arayüz üzerinden:

- Demo görseller kullanılabilir
- Kendi yol görüntüleri yüklenebilir
- Hasar analizi gerçekleştirilebilir

---

# 🤖 Model Eğitimi

Model eğitimi Ultralytics YOLO kullanılarak gerçekleştirilir.

Örnek eğitim komutu:

```bash
python scripts/train_yolo.py \
    --epochs 200 \
    --batch 16 \
    --imgsz 640 \
    --copy-best
```

Mac cihazlarda:

```bash
python scripts/train_yolo.py \
    --epochs 200 \
    --batch 8 \
    --imgsz 640 \
    --device mps \
    --copy-best
```

---

# 📊 Model Testi

Hızlı test:

```bash
python scripts/smoke_test_model.py --conf 0.25
```

Belirli görüntü üzerinde test:

```bash
python scripts/smoke_test_model.py \
    --image sample_images/example.jpg \
    --conf 0.25
```

---

# 📈 Dashboard Ayarları

Önerilen confidence aralıkları:

| Confidence | Kullanım |
|------------|-----------|
| 0.18 - 0.22 | Hassas tespit |
| 0.25 | Önerilen |
| 0.30 - 0.40 | Daha az false positive |

Final sunumunda:

```text
0.25
```

önerilir.

---

# 📋 Risk Değerlendirmesi

Sistem:

- Tespit edilen hasar sayısını
- Hasarlı alan oranını
- Model güven skorunu

birleştirerek risk puanı oluşturur.

Risk seviyeleri:

- Hasar Tespit Edilmedi
- Düşük Risk
- Orta Risk
- Yüksek Risk
- Kritik Risk

---

# 📄 CSV Raporlama

Dashboard üzerinden oluşturulan analiz sonuçları CSV formatında dışa aktarılabilir.

Örnek bilgiler:

```text
Hasar Türü
Güven Skoru
Koordinatlar
Risk Seviyesi
```

---

# 📚 Veri Seti

Veri seti:

- Roboflow üzerinde etiketlenmiştir
- YOLO formatına dönüştürülmüştür
- Eğitim / doğrulama / test kümelerine ayrılmıştır

Etiket sınıfı:

```yaml
names:
  0: road_damage
```

---

# 🎓 Akademik Kapsam

Bu proje kapsamında:

- Veri toplama
- Veri etiketleme
- Veri ön işleme
- YOLO model eğitimi
- Model değerlendirme
- Risk analizi
- Dashboard geliştirme

aşamaları gerçekleştirilmiştir.

---

# 👨‍💻 Geliştirici

Alim Can ERDOĞDU

Mersin Üniversitesi

Bilişim Sistemleri ve Teknolojileri

Dijital Görüntü Çözümleme Projesi

2026