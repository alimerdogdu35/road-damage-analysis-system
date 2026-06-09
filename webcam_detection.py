import cv2
from ultralytics import YOLO

model = YOLO('models/best.pt')
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    result = model(frame)
    cv2.imshow('Road Damage Detection', result[0].plot())
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
