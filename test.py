from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt


model = YOLO("runs/detect/train3/weights/best.pt")


image_path = "images/13.jpg"


results = model.predict(source=image_path, conf=0.5, save=False)

boxes = results[0].boxes.xywh.cpu().numpy()  
labels = results[0].names  
class_ids = results[0].boxes.cls.cpu().numpy()  
confidences = results[0].boxes.conf.cpu().numpy()  


image = cv2.imread(image_path)

for box, class_id, confidence in zip(boxes, class_ids, confidences):
    x, y, w, h = box
    x1, y1 = int(x - w / 2), int(y - h / 2)  
    x2, y2 = int(x + w / 2), int(y + h / 2)

    label = labels[int(class_id)]  

    # bounding box colors
    color = (0, 255, 0)  # Green
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    label_position = (x1, y1 - 10)
    cv2.putText(image, f"{label} ({confidence:.2f})", label_position, font, 0.5, color, 2)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


plt.imshow(image_rgb)
plt.axis('off')  
plt.show()
