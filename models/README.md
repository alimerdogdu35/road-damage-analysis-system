# Model Klasörü

Eğitim tamamlandıktan sonra oluşan ağırlık dosyasını bu klasöre şu isimle koyun:

```text
models/best.pt
```

Dashboard açıldığında `models/best.pt` dosyası varsa gerçek YOLO modeliyle çalışır.
Bu dosya yoksa uygulama demo/heuristic modda açılır ve örnek fotoğraflar üzerinde çalışır.

Model dosyasını GitHub'a yüklememek için `.gitignore` içinde `models/*.pt` dışlandı.
Teslimde büyük dosya sorununu önlemek için modeli ayrıca Drive üzerinden paylaşabilirsiniz.
