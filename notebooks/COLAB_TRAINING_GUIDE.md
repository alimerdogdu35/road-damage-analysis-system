# Google Colab Eğitim

!pip install ultralytics

from ultralytics import YOLO

model = YOLO('yolo11s.pt')

model.train(
    data='/content/data/road_damage_v4.yaml',
    epochs=200,
    imgsz=640,
    batch=16,
    patience=50,
    cache=True
)
