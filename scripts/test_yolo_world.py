
from pathlib import Path
from ultralytics import YOLOWorld

ROOT = Path(__file__).resolve().parents[1]

model = YOLOWorld(str(ROOT / "models" / "yolov8s-worldv2.pt"))

objects = [
    "person", "door", "window", "curtain",
    "mirror", "chair", "table", "sofa",
    "bed", "television", "laptop",
    "stairs", "cabinet", "lamp",
    "bottle", "computer monitor"
]

model.set_classes(objects)

results = model.predict(
    source=str(ROOT / "test.jpg"),
    conf=0.20,
    imgsz=640,
    device="cpu"
)

for result in results:
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        print(f"{name}: {confidence:.2f}")

    result.save(filename=str(ROOT / "test_result.jpg"))

print("Test completed! Open test_result.jpg")
