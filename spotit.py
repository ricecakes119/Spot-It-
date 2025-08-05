import os
import csv
from ultralytics import YOLO
import cv2
from collections import Counter, defaultdict

model = YOLO("runs/detect/train4/weights/last.pt")

image_folder = "images"
csv_file = "Predictions.csv"

with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["ID", "Class"]) 

for filename in os.listdir(image_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(image_folder, filename)
        
        results = model.predict(source=image_path, conf=0.05, save=False, augment = True)

        boxes = results[0].boxes.xywh.cpu().numpy()
        labels = results[0].names
        class_ids = results[0].boxes.cls.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()  #get confidence scores

        detected_classes = [labels[int(class_id)] for class_id in class_ids]

        label_counter = Counter(detected_classes)

        # Find labels appearing at least twice
        labels_with_multiple = [label for label, count in label_counter.items() if count >= 2]

        if labels_with_multiple:
            # Calculate total confidence for each label
            confidence_sum = defaultdict(float)
            for label, score in zip(detected_classes, scores):
                if label in labels_with_multiple:
                    confidence_sum[label] += score

            # Pick label with highest total confidence
            selected_label = max(confidence_sum, key=confidence_sum.get)

            with open(csv_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([filename, selected_label])

print(f"Done! Results saved to {csv_file}")
