from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data=r"C:\Users\dmk it win\Downloads\zeex-fire-detect\data\processed\detection\fire_smoke_annotated_yolo\data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        project="experiments",
        name="fire_smoke_yolo_final",
        patience=10
    )

if __name__ == "__main__":
    train()
