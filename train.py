from multiprocessing import freeze_support

if __name__ == '__main__':
    from ultralytics import YOLO

    model = YOLO('yolov8s.pt')

    model.train(data = "C:/Users/Jason/OneDrive/Desktop/VScode/CSE185/model/data.yaml", epochs=150, patience=30, imgsz = 640, batch = 16, device = 'cuda:0')