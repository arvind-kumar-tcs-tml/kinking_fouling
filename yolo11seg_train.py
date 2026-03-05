from ultralytics import YOLO

# Load YOLO11-L segmentation model
model = YOLO("yolo11l-seg.pt")

# Train
model.train(
    data="data.yaml",
    imgsz=1024,          # good for thin wires
    epochs=150,
    batch=4,             # adjust based on GPU
    device="cpu",            # GPU id (use "cpu" if needed)
    workers=8,

    optimizer="AdamW",
    lr0=1e-3,
    weight_decay=5e-4,

    patience=30,
    close_mosaic=20,

    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.4,
    degrees=0.0,         # avoid rotation (already augmented)
    translate=0.05,
    scale=0.1,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,

    amp=True,
    pretrained=True,
    verbose=True
)
