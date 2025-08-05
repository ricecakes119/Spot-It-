# Spot It! - Computer Vision Project (4th Place, 98.3% Accuracy)

This project is a **computer vision solution** for the popular game **Spot It!**, where the goal is to identify the matching symbol between two cards.  
Using **YOLOv8 (Ultralytics)** and Python, this program automatically detects duplicate symbols within images and outputs the result to a CSV file.

🏆 **Achievement**: Placed **4th** in the competition with an impressive **98.3% accuracy**.

---

## 🔑 Features
- **High accuracy (98.3%)** using a YOLOv8 object detection model.
- Detects and counts symbol occurrences in images.
- Automatically selects the most confident match when multiple duplicates are detected.
- Outputs predictions to a CSV file for easy review.

---

## 🛠 Tech Stack
- **Python 3.10
- **YOLOv8 (Ultralytics)**
- **OpenCV**
- **CSV for result storage**

---

## 📂 Project Structure

SpotIt/
├── images/ # Input folder for Spot It! card images
├── runs/detect/train4/ # YOLOv8 training folder (includes trained weights)
├── Predictions.csv # Output file containing predictions
└── spotit_predict.py # Main script (code provided above)


---

## 🚀 How It Works
1. Loads a trained **YOLOv8 model** (`last.pt`) from `runs/detect/train4/weights/`.
2. Iterates through all images in the `images/` folder.
3. Detects symbols on each card using object detection.
4. Counts symbols and finds those that appear at least twice.
5. Selects the symbol with the **highest confidence sum** and writes it to `Predictions.csv`.

