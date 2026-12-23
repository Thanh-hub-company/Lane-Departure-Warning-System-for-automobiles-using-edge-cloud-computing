"""Camera AI Service (S2): Ultra-low-latency object detection for Blind-Spot Warning.

Optimizations:
- Eager background warmup at server startup (eliminates cold-start latency)
- Input frame downscaling (max 480px) + imgsz=320 inference
- torch.inference_mode() + tuned CPU threads
"""

import base64
import os
import threading
import time
import cv2
import numpy as np
import torch

# COCO class IDs + Custom Blind-Spot class names
VEHICLE_CLASS_MAP = {
    1: "Xe đạp",       # bicycle
    2: "Ô tô",         # car
    3: "Xe máy",       # motorcycle
    5: "Ô tô (Bus)",   # bus
    7: "Ô tô (Tải)",   # truck
}

CUSTOM_CLASS_MAP = {
    0: "Ô tô",
    1: "Xe máy",
    2: "Xe đạp",
    3: "Xe ba gác",
}


class CameraS2Detector:
    def __init__(self, model_name=None, conf_threshold=0.14, imgsz=512, max_input_dim=640):
        custom_weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "blindspot_s2_best.pt")
        self._is_custom = model_name is None and os.path.isfile(custom_weights)
        self.model_name = model_name or (custom_weights if self._is_custom else "yolov8n.pt")
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.max_input_dim = max_input_dim
        self._model = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_attempted = False
        self._backend = "uninitialized"
        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._frame_count = 0
        self._last_shape = None
        self._cached_env_mode = "normal"
        self._cached_env_label = "Bình thường"
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        self._gamma_lut_low = np.array([min(255, int(((i / 255.0) ** 0.50) * 255)) for i in range(256)], dtype=np.uint8)
        self._gamma_lut_very_low = np.array([min(255, int(((i / 255.0) ** 0.30) * 255)) for i in range(256)], dtype=np.uint8)

    def warmup_async(self):
        """Warm up model in background so first API call has zero cold-start delay."""
        threading.Thread(target=self._ensure_model, daemon=True).start()

    def _ensure_model(self):
        with self._lock:
            if self._load_attempted:
                return
            self._load_attempted = True
            try:
                cv2.setNumThreads(2)
                torch.set_num_threads(min(2, max(1, (os_cpu_count() or 2))))
                from ultralytics import YOLO
                self._model = YOLO(self.model_name)
                # Warmup pass with dummy frame
                dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
                with torch.inference_mode():
                    self._model.predict(dummy, imgsz=self.imgsz, conf=self.conf_threshold, device=self._device, verbose=False)
                model_label = os.path.basename(self.model_name)
                if not self._is_custom:
                    model_label += " COCO fallback"
                self._backend = f"YOLOv8-Fast ({model_label}, {self._device}, imgsz={self.imgsz})"
            except Exception as exc:
                self._model = None
                self._backend = f"OpenCV-Fallback ({exc})"

    def enhance_by_environment(self, frame, force_recompute: bool = False):
        """Tự động nhận diện môi trường định kỳ (mỗi 10 frame video, hoặc luôn tính lại cho ảnh tĩnh)."""
        t0 = time.perf_counter()
        cur_shape = frame.shape[:2]
        need_eval = force_recompute or (self._last_shape != cur_shape)
        if not force_recompute:
            self._frame_count += 1
            need_eval = need_eval or self._frame_count == 1 or (self._frame_count % 10) == 0
        if need_eval:
            self._last_shape = cur_shape
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y_ch = ycrcb[:, :, 0]
            mean_luma = float(np.mean(y_ch))
            std_luma = float(np.std(y_ch))
            lap_var = float(cv2.Laplacian(y_ch, cv2.CV_16S).var())

            tags = []
            mode = []
            if mean_luma < 60.0:
                tags.append("Ban đêm (Auto Sáng+)")
                mode.append("very_low")
            elif mean_luma < 95.0:
                tags.append("Thiếu sáng (Auto Sáng)")
                mode.append("low")
            elif std_luma < 40.0:
                tags.append("Mưa/Mù (Auto Rõ)")
                mode.append("haze")
            if lap_var < 95.0:
                tags.append("Cam mờ (Auto Nét)")
                mode.append("blur")

            self._cached_env_mode = "+".join(mode) if mode else "normal"
            self._cached_env_label = " + ".join(tags) if tags else "Bình thường"

        if self._cached_env_mode == "normal":
            return frame, self._cached_env_label, 0.0

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_ch = ycrcb[:, :, 0]
        if "very_low" in self._cached_env_mode:
            y_ch = cv2.LUT(y_ch, self._gamma_lut_very_low)
            y_ch = self._clahe.apply(y_ch)
        elif "low" in self._cached_env_mode:
            y_ch = cv2.LUT(y_ch, self._gamma_lut_low)
            y_ch = self._clahe.apply(y_ch)
        elif "haze" in self._cached_env_mode:
            y_ch = self._clahe.apply(y_ch)

        ycrcb[:, :, 0] = y_ch
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        if "blur" in self._cached_env_mode:
            blur = cv2.GaussianBlur(out, (0, 0), 1.2)
            out = cv2.addWeighted(out, 1.45, blur, -0.45, 0)

        enhance_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return out, self._cached_env_label, enhance_ms

    def detect_bytes(
        self,
        image_bytes: bytes,
        return_image: bool = True,
        draw_boxes: bool = True,
        camera_mount: str = "dual_side",
        force_env_recompute: bool = None,
    ):
        """Run S2 object detection on raw JPEG/PNG bytes and measure real latency."""
        t0 = time.perf_counter()
        image_kb = round(len(image_bytes) / 1024.0, 1)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {
                "ok": False,
                "error": "Không giải mã được ảnh đầu vào",
                "detections": [],
                "warning": "NO",
                "inference_ms": 0.0,
                "image_kb": image_kb,
            }

        # Downscale large frames to reduce memory & inference time
        h, w = frame.shape[:2]
        max_dim = max(h, w)
        if max_dim > self.max_input_dim:
            scale = self.max_input_dim / float(max_dim)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
            h, w = frame.shape[:2]

        # Tự động xử lý ảnh theo môi trường (tối, mưa/mù, cam mờ)
        recompute = return_image if force_env_recompute is None else bool(force_env_recompute)
        frame, env_condition, enhance_ms = self.enhance_by_environment(frame, force_recompute=recompute)

        self._ensure_model()
        detections = []
        ego_door_open_hint = False
        if camera_mount == "left_side":
            center_side = "Trái"
        elif camera_mount == "right_side":
            center_side = "Phải"
        elif camera_mount == "dual_side":
            center_side = "Trái"
        else:
            center_side = "Sau" if camera_mount == "rear" else "Trực diện"

        if self._model is not None:
            target_classes = list(CUSTOM_CLASS_MAP.keys()) if self._is_custom else list(VEHICLE_CLASS_MAP.keys())
            infer_imgsz = 640 if return_image else self.imgsz
            with self._infer_lock, torch.inference_mode():
                results = self._model.predict(
                    frame,
                    imgsz=infer_imgsz,
                    conf=self.conf_threshold,
                    classes=target_classes,
                    device=self._device,
                    verbose=False,
                )
            for res in results:
                if res.boxes is None:
                    continue
                class_map = CUSTOM_CLASS_MAP if self._is_custom else VEHICLE_CLASS_MAP
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id not in class_map:
                        continue
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    cx_norm = ((x1 + x2) / 2.0) / max(1, w)
                    if camera_mount == "dual_side":
                        side = "Trái" if cx_norm < 0.5 else "Phải"
                    elif camera_mount in ("left_side", "right_side"):
                        side = center_side
                    else:
                        side = "Trái" if cx_norm < 0.38 else ("Phải" if cx_norm > 0.62 else center_side)
                    label = class_map[cls_id]
                    nx1, ny1, nx2, ny2 = x1 / max(1, w), y1 / max(1, h), x2 / max(1, w), y2 / max(1, h)
                    nbw, nbh = nx2 - nx1, ny2 - ny1

                    # Ignore the ego vehicle's own body / side-mirror / open door in side-camera views
                    if "Ô tô" in label:
                        if camera_mount == "dual_side" and (
                            (nx1 < 0.48 and nx2 > 0.52)
                            or (nx1 <= 0.72 and nx2 >= 0.32 and nbh >= 0.20)
                            or (cx_norm >= 0.50 and nx1 <= 0.75 and conf < 0.55)
                            or (nbh >= 0.30 and 0.18 <= cx_norm <= 0.85)
                        ):
                            if nx2 >= 0.65:
                                ego_door_open_hint = True
                            continue
                        if camera_mount == "left_side" and nx2 >= 0.88 and ny2 >= 0.78 and nbw >= 0.25:
                            continue
                        if camera_mount == "right_side" and nx1 <= 0.12 and ny2 >= 0.78 and nbw >= 0.25:
                            ego_door_open_hint = True
                            continue

                    detections.append({
                        "label": label,
                        "confidence": round(conf, 2),
                        "bbox": [x1, y1, x2, y2],
                        "norm_bbox": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                        "side": side,
                    })

            # Deduplicate overlapping "Xe đạp" when "Xe máy" is already detected on the same object
            motorbikes = [d for d in detections if d["label"] == "Xe máy"]
            if motorbikes:
                deduped = []
                for d in detections:
                    if d["label"] == "Xe đạp":
                        bx1, by1, bx2, by2 = d["bbox"]
                        b_area = max(1, (bx2 - bx1) * (by2 - by1))
                        dup = False
                        for mb in motorbikes:
                            mx1, my1, mx2, my2 = mb["bbox"]
                            ix1, iy1 = max(bx1, mx1), max(by1, my1)
                            ix2, iy2 = min(bx2, mx2), min(by2, my2)
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            if (inter / b_area) >= 0.45:
                                dup = True
                                break
                        if dup:
                            continue
                    deduped.append(d)
                detections = deduped

            # Merge/suppress "Người đi bộ" (rider) boxes sitting on a "Xe máy" / "Xe đạp"
            two_wheelers = [d for d in detections if d["label"] in ("Xe máy", "Xe đạp")]
            if two_wheelers:
                filtered = []
                for d in detections:
                    if d["label"] == "Người đi bộ":
                        px1, py1, px2, py2 = d["bbox"]
                        pw = max(1, px2 - px1)
                        is_rider = False
                        for tw in two_wheelers:
                            tx1, ty1, tx2, ty2 = tw["bbox"]
                            x_ov = max(0, min(px2, tx2) - max(px1, tx1))
                            if (x_ov / pw) >= 0.35 and py2 >= (ty1 - 0.20 * max(1, ty2 - ty1)) and py1 <= ty2:
                                is_rider = True
                                break
                        if is_rider:
                            continue
                    filtered.append(d)
                detections = filtered

            if return_image and draw_boxes:
                for d in detections:
                    x1, y1, x2, y2 = d["bbox"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        frame,
                        f"{_ascii_label(d['label'])} {int(d['confidence'] * 100)}%",
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2,
                    )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        annotated_b64 = None
        if return_image:
            _, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            annotated_b64 = f"data:image/jpeg;base64,{base64.b64encode(enc.tobytes()).decode('ascii')}"

        return {
            "ok": True,
            "backend": self._backend,
            "env_condition": env_condition,
            "enhance_ms": enhance_ms,
            "frame_w": w,
            "frame_h": h,
            "detections": detections,
            "ego_door_open_hint": ego_door_open_hint,
            "warning": "YES" if len(detections) > 0 else "NO",
            "inference_ms": inference_ms,
            "image_kb": image_kb,
            "annotated_image": annotated_b64,
        }


def _ascii_label(label: str) -> str:
    table = {
        "Ô tô": "O to",
        "Ô tô (Bus)": "Xe Bus",
        "Ô tô (Tải)": "Xe Tai",
        "Xe máy": "Xe may",
        "Xe đạp": "Xe dap",
        "Xe ba gác": "Xe ba gac",
        "Người đi bộ": "Nguoi di bo",
    }
    return table.get(label, "Xe")


def os_cpu_count():
    import os
    return os.cpu_count()
