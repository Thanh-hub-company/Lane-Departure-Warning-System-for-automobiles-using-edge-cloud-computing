"""Extract frames from real traffic/dashcam videos (or image folders) and
auto-label them into YOLO format for training Camera AI Service (S2).

Classes:
  0: car (ô tô)
  1: motorbike (xe máy)
  2: bicycle (xe đạp)
  3: three_wheeler (xe ba gác - review/label manually or via Roboflow)

Usage:
  python prepare_real_dataset.py --video path/to/dashcam.mp4 --interval 15
  python prepare_real_dataset.py --images path/to/raw_images
"""

import argparse
import os
import random
import shutil
import cv2
from ultralytics import YOLO

# Map COCO class IDs from yolov8n.pt -> Blind-Spot S2 class IDs
COCO_TO_BLINDSPOT = {
    2: 0,  # car -> car
    5: 0,  # bus -> car
    7: 0,  # truck -> car
    3: 1,  # motorcycle -> motorbike
    1: 2,  # bicycle -> bicycle
}

CLASS_NAMES = ["car", "motorbike", "bicycle", "three_wheeler"]


def ensure_dataset_dirs(out_dir):
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)


def write_data_yaml(out_dir):
    yaml_path = os.path.join(out_dir, "data.yaml")
    abs_dir = os.path.abspath(out_dir).replace("\\", "/")
    content = (
        f"path: {abs_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    return yaml_path


def extract_frames_from_video(video_path, temp_dir, interval=15, max_frames=500):
    os.makedirs(temp_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    saved = []
    idx = 0
    while len(saved) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % interval == 0:
            fname = f"frame_{idx:06d}.jpg"
            fpath = os.path.join(temp_dir, fname)
            cv2.imwrite(fpath, frame)
            saved.append(fpath)
        idx += 1
    cap.release()
    return saved


def auto_label_and_split(image_paths, out_dir, val_ratio=0.2, conf=0.20, imgsz=640, model_path="yolov8n.pt"):
    ensure_dataset_dirs(out_dir)
    model = YOLO(model_path)

    paths = list(image_paths)
    random.seed(42)
    random.shuffle(paths)

    labeled_count = 0
    total_boxes = 0

    for i, img_path in enumerate(paths):
        split = "val" if (i < max(1, int(len(paths) * val_ratio)) and len(paths) > 1) else "train"
        base = os.path.splitext(os.path.basename(img_path))[0]
        dst_img = os.path.join(out_dir, "images", split, f"{base}.jpg")
        dst_lbl = os.path.join(out_dir, "labels", split, f"{base}.txt")

        frame = cv2.imread(img_path)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        cv2.imwrite(dst_img, frame)

        results = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)
        lines = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                coco_id = int(box.cls[0].item())
                if coco_id not in COCO_TO_BLINDSPOT:
                    continue
                bs_id = COCO_TO_BLINDSPOT[coco_id]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"{bs_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        if lines:
            labeled_count += 1
            total_boxes += len(lines)

    yaml_path = write_data_yaml(out_dir)
    return {
        "total_images": len(paths),
        "labeled_images": labeled_count,
        "total_boxes": total_boxes,
        "data_yaml": yaml_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare real image dataset for Camera S2.")
    parser.add_argument("--video", type=str, default=None, help="Path to real traffic/dashcam video (.mp4)")
    parser.add_argument("--images", type=str, default=None, help="Path to folder of real images")
    parser.add_argument("--out", type=str, default="datasets/blindspot_real", help="Output YOLO dataset folder")
    parser.add_argument("--interval", type=int, default=15, help="Extract 1 frame every N video frames")
    parser.add_argument("--max_frames", type=int, default=500, help="Max frames to extract from video")
    parser.add_argument("--conf", type=float, default=0.20, help="Auto-label confidence threshold")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Teacher YOLO model for auto-labeling (e.g., yolov8s.pt)")
    args = parser.parse_args()

    image_paths = []
    temp_dir = os.path.join(args.out, "_raw_frames")

    if args.video:
        print(f"Extracting frames from video: {args.video} ...")
        image_paths.extend(extract_frames_from_video(args.video, temp_dir, args.interval, args.max_frames))

    if args.images and os.path.isdir(args.images):
        for fname in os.listdir(args.images):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                image_paths.append(os.path.join(args.images, fname))

    if not image_paths:
        print("Chưa có ảnh/video đầu vào. Hãy truyền --video <file.mp4> hoặc --images <thư_mục_ảnh>.")
        return

    summary = auto_label_and_split(image_paths, args.out, conf=args.conf, model_path=args.model)
    if os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("Dataset ready:", summary)
    print(f"Next step: python train_camera_s2.py --data {summary['data_yaml']}")


if __name__ == "__main__":
    main()
