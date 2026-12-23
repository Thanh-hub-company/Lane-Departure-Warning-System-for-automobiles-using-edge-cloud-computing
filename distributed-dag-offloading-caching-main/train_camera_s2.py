"""Fine-tune YOLOv8n on real traffic dataset for Blind-Spot Camera AI (Service S2).

After training, copies best weights to: models/blindspot_s2_best.pt
which is automatically loaded by camera_service.py.

Usage:
  python train_camera_s2.py --data datasets/blindspot_real/data.yaml --epochs 50
"""

import argparse
import os
import shutil
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train/Fine-tune Blind-Spot Camera S2 YOLOv8n model.")
    parser.add_argument("--data", type=str, default="datasets/blindspot_real/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=480, help="Training image size (480 improves small/angled vehicle recall)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--base_model", type=str, default="yolov8n.pt", help="Pretrained base weights")
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Không tìm thấy {args.data}. Hãy chạy prepare_real_dataset.py trước.")

    model = YOLO(args.base_model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        mosaic=1.0,
        fliplr=0.5,
        hsv_v=0.4,
        scale=0.5,
        project="runs/blindspot_s2",
        name="exp",
        exist_ok=True,
    )

    best_src = os.path.join(str(results.save_dir), "weights", "best.pt")
    os.makedirs("models", exist_ok=True)
    best_dst = os.path.join("models", "blindspot_s2_best.pt")
    if os.path.isfile(best_src):
        shutil.copy2(best_src, best_dst)
        print(f"Saved trained S2 weights to: {best_dst}")
    else:
        print("Training finished, check runs/blindspot_s2/exp/weights/ for weights.")


if __name__ == "__main__":
    main()
