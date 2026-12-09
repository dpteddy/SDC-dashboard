from ultralytics import YOLO
import cv2

model = YOLO("yolov8s.pt")

image_path = "frames/camera004_2026-12-09_09-08-44.png"

frame = cv2.imread(image_path)

results = model(frame, conf=0.4)

# Display detections
annotated = results[0].plot()

cv2.imshow("YOLO Test", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nPeople detections:")

for box in results[0].boxes:

    class_id = int(box.cls.item())

    if model.names[class_id] == "person":

        x1, y1, x2, y2 = box.xyxy[0]

        print(
            f"x1={float(x1):.0f}, "
            f"y1={float(y1):.0f}, "
            f"x2={float(x2):.0f}, "
            f"y2={float(y2):.0f}"
        )