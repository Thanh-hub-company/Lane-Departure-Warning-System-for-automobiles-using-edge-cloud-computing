"""Real-World Sensor Abstraction & Fusion Layer for In-Vehicle Deployment.

Supports:
1. Optional Serial/UART Radar (24GHz/77GHz) & OBD-II Speed/Turn-Signal reader.
2. Camera-based distance & size fallback when physical radar is not connected.
3. Turn-signal-aware S4 escalation (SAFE / WARNING / CRITICAL).
"""

import base64
import math
import time
import cv2
import numpy as np
from camera_service import _ascii_label
from collision_service import HybridCollisionS4, risk_sort_key


class RealRoadFusionEngine:
    """Runs S1 -> S2 -> S3 -> S4 on real camera frames + optional Radar/OBD-II telemetry."""

    def __init__(self, camera_detector):
        self.camera = camera_detector
        self.s4 = HybridCollisionS4(ttc_threshold_s=2.5, critical_dist_m=10.0)
        self._prev_tracks = {}
        self._last_frame_ts = None

    def reset_tracks(self):
        """Reset temporal video tracking state (call on video change, seek, or loop)."""
        self._prev_tracks.clear()
        self._last_frame_ts = None
        if hasattr(self.camera, "_frame_count"):
            self.camera._frame_count = 0
        if hasattr(self.camera, "_last_shape"):
            self.camera._last_shape = None

    @staticmethod
    def estimate_distance_from_bbox(bbox, frame_w, frame_h, label):
        """Estimate approximate distance (m) and physical size from bounding box height."""
        x1, y1, x2, y2 = bbox
        box_h = max(12, y2 - y1)
        box_w = max(10, x2 - x1)
        # Approximate real-world object dimensions (meters)
        if "Người đi bộ" in label:
            ref_h, ref_w = 1.65, 0.55
        elif "Xe máy" in label or "Xe đạp" in label:
            ref_h, ref_w = 1.15, 0.75
        elif "Tải" in label or "Bus" in label:
            ref_h, ref_w = 2.80, 2.30
        else:
            ref_h, ref_w = 1.55, 1.85

        # Detect boxes clipped at frame edges so partial visibility does not distort width/heavy-vehicle logic
        clipped = (x1 <= 2) or (x2 >= frame_w - 2) or (y2 >= frame_h - 2)
        # Pinhole approximation assuming ~65 deg vertical FOV
        focal_px = frame_h / (2.0 * math.tan(math.radians(32.5)))
        dist_m = max(1.5, min(60.0, (ref_h * focal_px) / box_h))
        if clipped:
            est_w = ref_w
        else:
            est_w = round(ref_w * (box_w / max(1.0, box_h * 0.9)), 2)
            # Clamp to realistic bounds for the detected class so sideways cars aren't flagged as heavy trucks
            est_w = min(ref_w * 1.10, max(0.45, est_w))
        return round(dist_m, 2), round(est_w, 2), ref_h

    @staticmethod
    def _is_in_ego_lane_or_encroaching(norm_bbox, cx_norm, prev_cx, dist_m):
        """Check if target is strictly inside ego's near driving lane or actively encroaching."""
        nx1, _, nx2, ny2 = norm_bbox
        lane_half_w = 0.12 + 0.12 * max(0.0, ny2 - 0.42)
        lane_left = 0.5 - lane_half_w
        lane_right = 0.5 + lane_half_w
        box_w = max(0.01, nx2 - nx1)
        overlap = max(0.0, min(nx2, lane_right) - max(nx1, lane_left))
        in_lane = (lane_left <= cx_norm <= lane_right) or (
            (overlap / box_w) >= 0.35 and 0.34 <= cx_norm <= 0.66
        )
        encroaching = False
        if prev_cx is not None and dist_m <= 18.0:
            if cx_norm < lane_left and (cx_norm - prev_cx) > 0.02 and cx_norm >= 0.30:
                encroaching = True
            elif cx_norm > lane_right and (prev_cx - cx_norm) > 0.02 and cx_norm <= 0.70:
                encroaching = True
        return in_lane or encroaching

    @staticmethod
    def _draw_fused_annotations(data_url: str, targets: list, camera_mount: str = "dual_side") -> str:
        """Overlay S4-colored bounding boxes (RED/ORANGE/GREEN) matching the alert strip."""
        if not data_url or (not targets and camera_mount != "dual_side"):
            return data_url
        try:
            raw_b64 = data_url.split(",", 1)[-1]
            arr = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return data_url
            fh, fw = frame.shape[:2]
            placed_rects = []
            if camera_mount == "dual_side":
                cv2.line(frame, (fw // 2, 0), (fw // 2, fh), (248, 189, 56), 2)
                cv2.rectangle(frame, (6, 4), (175, 26), (15, 23, 42), -1)
                cv2.rectangle(frame, (fw // 2 + 6, 4), (fw // 2 + 185, 26), (15, 23, 42), -1)
                cv2.putText(frame, "CAM TRAI - LEFT", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
                cv2.putText(frame, "CAM PHAI - RIGHT", (fw // 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
                placed_rects.extend([(6, 4, 175, 26), (fw // 2 + 6, 4, fw // 2 + 185, 26)])
            for t in targets:
                x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
                lvl = t.get("alert_level", "SAFE")
                if lvl == "CRITICAL":
                    color, thick, tag = (0, 0, 255), 3, "CRIT"
                elif lvl == "WARNING":
                    color, thick, tag = (0, 165, 255), 2, "WARN"
                else:
                    color, thick, tag = (0, 180, 0), 1, "SAFE"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                dist_txt = f"{t['distance_m']:.1f}m" if t.get("distance_m") is not None else ""
                text = f"{_ascii_label(t['label'])} {int(t['confidence'] * 100)}% {dist_txt} [{tag}]"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                lx1 = max(2, min(x1, fw - tw - 10))
                lx2 = lx1 + tw + 8
                ly2 = max(th + 8, y1 - 2)
                ly1 = ly2 - th - 8
                # Shift vertically to avoid overlapping any already-placed label
                for _ in range(12):
                    hit = any(not (lx2 <= rx1 or lx1 >= rx2 or ly2 <= ry1 or ly1 >= ry2) for rx1, ry1, rx2, ry2 in placed_rects)
                    if not hit:
                        break
                    if ly1 - (th + 10) >= 28:
                        ly2 -= (th + 10)
                        ly1 -= (th + 10)
                    else:
                        ly2 += (th + 10)
                        ly1 += (th + 10)
                placed_rects.append((lx1, ly1, lx2, ly2))
                cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, -1)
                cv2.putText(
                    frame,
                    text,
                    (lx1 + 4, ly2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (255, 255, 255),
                    1,
                )
            _, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return f"data:image/jpeg;base64,{base64.b64encode(enc.tobytes()).decode('ascii')}"
        except Exception:
            return data_url

    def process_frame(
        self,
        image_bytes: bytes,
        ego_speed_kmh: float = 50.0,
        left_blinker: bool = False,
        right_blinker: bool = False,
        drive_mode: str = "normal",
        radar_distance_m: float = None,
        radar_closing_mps: float = None,
        return_image: bool = True,
        camera_mount: str = "dual_side",
        frame_ts_ms: float = None,
    ):
        t_start = time.perf_counter()
        cam_res = self.camera.detect_bytes(
            image_bytes,
            return_image=return_image,
            draw_boxes=False,
            camera_mount=camera_mount,
            force_env_recompute=return_image,
        )
        if not cam_res.get("ok"):
            return cam_res

        ego_speed_mps = max(0.0, float(ego_speed_kmh) / 3.6)
        detections = cam_res.get("detections", [])
        fused_targets = []
        drawn_targets = []
        has_right_dropoff = False
        is_live_video = not return_image
        if is_live_video:
            if frame_ts_ms is not None:
                now = float(frame_ts_ms) / 1000.0
                # Auto-reset tracks when video loops backward or user scrubs forward abruptly
                if self._last_frame_ts is not None and (now < self._last_frame_ts or (now - self._last_frame_ts) > 2.5):
                    self._prev_tracks.clear()
                self._last_frame_ts = now
            else:
                now = time.perf_counter()
            self._prev_tracks = {k: v for k, v in self._prev_tracks.items() if 0.0 <= (now - v["t"]) <= 2.5}
        else:
            now = time.perf_counter()

        # Use actual resized frame dimensions from CameraS2Detector when available
        frame_w = int(cam_res.get("frame_w") or 0)
        frame_h = int(cam_res.get("frame_h") or 0)
        if frame_w <= 0 or frame_h <= 0:
            frame_h, frame_w = 360, 480
            for det in detections:
                bbox = det["bbox"]
                frame_w = max(frame_w, bbox[2] + 10)
                frame_h = max(frame_h, bbox[3] + 10)

        focal_px = frame_h / (2.0 * math.tan(math.radians(32.5)))

        # Precompute geometry so optional external radar binds to the most relevant target (not arbitrary idx==0)
        precomp = []
        for idx, det in enumerate(detections):
            label = det["label"]
            dist_est, w_m, h_m = self.estimate_distance_from_bbox(det["bbox"], frame_w, frame_h, label)
            norm_bbox = det.get("norm_bbox") or [
                det["bbox"][0] / max(1, frame_w),
                det["bbox"][1] / max(1, frame_h),
                det["bbox"][2] / max(1, frame_w),
                det["bbox"][3] / max(1, frame_h),
            ]
            cx_norm = 0.5 * (norm_bbox[0] + norm_bbox[2])
            cy_norm = 0.5 * (norm_bbox[1] + norm_bbox[3])
            in_lane_init = self._is_in_ego_lane_or_encroaching(norm_bbox, cx_norm, None, dist_est)
            precomp.append((idx, det, dist_est, w_m, h_m, norm_bbox, cx_norm, cy_norm, in_lane_init))

        radar_target_idx = None
        if precomp and (radar_distance_m is not None or radar_closing_mps is not None):
            radar_target_idx = min(
                precomp,
                key=lambda item: (0 if item[8] else 1, item[2]),
            )[0]

        for idx, det, dist_est, w_m, h_m, norm_bbox, cx_norm, cy_norm, _ in precomp:
            label = det["label"]
            bx1, by1, bx2, by2 = det["bbox"]
            box_h = max(1.0, float(by2 - by1))
            aspect_wh = (bx2 - bx1) / box_h

            use_radar = (radar_target_idx is not None and idx == radar_target_idx)
            dist_m = float(radar_distance_m) if (use_radar and radar_distance_m is not None) else dist_est
            prev_cx = None
            has_prev = False
            velocity_estimated = False
            track_key = None
            prev_warn_streak = 0

            if use_radar and radar_closing_mps is not None:
                closing_mps = float(radar_closing_mps)
                has_prev = True
            elif is_live_video:
                # Match previous track by label + spatial proximity + similar scale to avoid jumping between cars
                candidates = [
                    (k, v) for k, v in self._prev_tracks.items()
                    if k.startswith(f"{label}_")
                    and 0.05 <= (now - v["t"]) <= 1.5
                    and abs(v.get("cx", cx_norm) - cx_norm) <= 0.12
                    and abs(v.get("cy", cy_norm) - cy_norm) <= 0.12
                    and 0.55 <= (box_h / max(1.0, v.get("bh", box_h))) <= 1.8
                ]
                prev_item = (
                    min(candidates, key=lambda kv: abs(kv[1]["cx"] - cx_norm) + abs(kv[1]["cy"] - cy_norm))
                    if candidates
                    else None
                )
                track_key = prev_item[0] if prev_item else f"{label}_{idx}_{round(cx_norm, 2)}"
                prev = prev_item[1] if prev_item else None
                if prev is not None:
                    dt = max(0.08, now - prev["t"])
                    # EMA smooth distance first to damp 1-2px YOLO bbox jitter before differentiating
                    alpha_d = 0.60
                    smooth_d = alpha_d * dist_m + (1.0 - alpha_d) * prev["d"]
                    raw_closing = (prev["d"] - smooth_d) / dt
                    raw_closing = max(-15.0, min(35.0, raw_closing))
                    # Deadzone suppresses tiny stationary bbox noise (< 1.6 km/h drift)
                    if abs(raw_closing) < 0.45:
                        raw_closing = 0.0
                    prev_c = prev.get("c")
                    closing_mps = (0.35 * raw_closing + 0.65 * prev_c) if prev_c is not None else raw_closing
                    dist_m = smooth_d
                    prev_cx = prev.get("cx")
                    prev_warn_streak = int(prev.get("warn_streak", 0))
                    has_prev = True
                    self._prev_tracks[track_key] = {
                        "d": dist_m, "t": now, "cx": cx_norm, "cy": cy_norm, "bh": box_h,
                        "c": closing_mps, "warn_streak": prev_warn_streak,
                    }
                else:
                    closing_mps = 0.0
                    self._prev_tracks[track_key] = {
                        "d": dist_m, "t": now, "cx": cx_norm, "cy": cy_norm, "bh": box_h,
                        "warn_streak": 0,
                    }
            else:
                # Single static photo without radar has no temporal velocity: do NOT fabricate head-on speed
                closing_mps = 0.0
                velocity_estimated = True

            is_pedestrian = "Người đi bộ" in label
            lateral_m = abs(cx_norm - 0.5) * frame_w * dist_m / max(1.0, focal_px)
            max_lat = 1.6 if is_pedestrian else 2.0
            if camera_mount == "dual_side":
                in_ego_lane = False
                effective_side = "Trái" if cx_norm < 0.5 else "Phải"
                side_corridor_ok = True
            elif camera_mount in ("left_side", "right_side"):
                in_ego_lane = False
                effective_side = "Trái" if camera_mount == "left_side" else "Phải"
                side_corridor_ok = (cx_norm <= 0.78) if camera_mount == "left_side" else (cx_norm >= 0.22)
            else:
                side_corridor_ok = True
                in_ego_lane = (lateral_m <= max_lat) and self._is_in_ego_lane_or_encroaching(norm_bbox, cx_norm, prev_cx, dist_m)
                # Align side label with the ego-lane trapezoid so close center cars are not mislabeled Left/Right
                if in_ego_lane:
                    effective_side = "Sau" if camera_mount == "rear" else "Trực diện"
                else:
                    effective_side = det["side"]

            is_own_door_passenger = (
                is_pedestrian
                and effective_side == "Phải"
                and dist_m <= 5.0
                and (
                    (camera_mount == "dual_side" and cx_norm <= 0.76)
                    or (camera_mount == "right_side" and cx_norm <= 0.50)
                )
                and (drive_mode == "door_open" or cam_res.get("ego_door_open_hint") or ego_speed_kmh < 5.0)
            )
            if is_own_door_passenger:
                has_right_dropoff = True
                continue

            side_max_dist = 20.0 if drive_mode == "door_open" else (16.0 if drive_mode == "merging" else 12.0)
            side_max_lat = 2.8 if drive_mode == "door_open" else (3.5 if drive_mode == "merging" else 4.5)
            in_blindspot_side = (
                side_corridor_ok
                and effective_side in ("Trái", "Phải")
                and (not is_pedestrian or dist_m <= 6.0)
                and dist_m <= side_max_dist
                and lateral_m <= side_max_lat
            )
            blinker_conflict = (
                ((effective_side == "Trái" and left_blinker) or (effective_side == "Phải" and right_blinker))
                and lateral_m <= 4.5
                and (
                    (dist_m <= (6.0 if is_pedestrian else 12.0) and (closing_mps >= -2.5 or dist_m <= 4.5))
                    or (not is_pedestrian and closing_mps > 1.0 and dist_m <= 20.0)
                )
            )
            # Only warn in near range (<= 10m for pedestrians, <= 15m normal vehicles, <= 25m if fast closing/door_open)
            if is_pedestrian:
                within_near_range = (dist_m <= 10.0)
            else:
                within_near_range = (dist_m <= 15.0) or (dist_m <= 25.0 and (closing_mps >= 8.0 or drive_mode == "door_open"))

            is_sideways_parked = (
                aspect_wh >= 1.35 and abs(closing_mps) <= 2.5 and not in_blindspot_side and dist_m > 4.5
            )
            if is_live_video:
                is_stationary_parked = (
                    is_sideways_parked
                    or (not in_blindspot_side and not has_prev and dist_m > 4.5)
                    or (not in_blindspot_side and has_prev and closing_mps <= 0.5 and dist_m > 6.0)
                    or (
                        in_blindspot_side
                        and (
                            (drive_mode == "normal" and ego_speed_kmh < 1.0 and closing_mps <= 0.5 and not blinker_conflict)
                            or (drive_mode in ("door_open", "merging") and has_prev and closing_mps < -1.5 and dist_m > 4.5)
                            or (has_prev and closing_mps < -2.5 and dist_m > 4.5)
                        )
                    )
                )
            else:
                is_stationary_parked = is_sideways_parked or (
                    in_blindspot_side and drive_mode == "normal" and ego_speed_kmh < 1.0 and not blinker_conflict and closing_mps <= 0.5
                )

            if (
                (not within_near_range)
                or (not in_ego_lane and not in_blindspot_side and not blinker_conflict)
                or (is_stationary_parked and not blinker_conflict)
            ):
                s4_res = {"warning": "NO", "alert_level": "SAFE", "ttc_s": None, "ai_risk_pct": 0.0}
                level = "SAFE"
            else:
                if camera_mount == "rear" and in_ego_lane:
                    rel_angle = 170.0
                elif in_ego_lane:
                    rel_angle = 15.0
                else:
                    rel_angle = 105.0
                s4_res = self.s4.evaluate(
                    distance_m=dist_m,
                    ego_speed_mps=ego_speed_mps,
                    closing_speed_mps=closing_mps,
                    rel_angle_deg=rel_angle,
                    vehicle_type=label,
                    width_m=w_m,
                    height_m=h_m,
                )
                level = s4_res.get("alert_level", "WARNING" if s4_res["warning"] == "YES" else "SAFE")
                # Without blinker conflict, door-open/merging, or active closing speed, cap at WARNING (no false CRITICAL on static frames)
                if level == "CRITICAL" and (not blinker_conflict) and drive_mode == "normal" and closing_mps <= 0.5:
                    level = "WARNING"
                if in_blindspot_side and drive_mode in ("door_open", "merging"):
                    s4_res["warning"] = "YES"
                    level = "CRITICAL" if (dist_m <= 14.0 or closing_mps >= 0.8) else "WARNING"
                if blinker_conflict and (s4_res["warning"] == "YES" or dist_m <= 12.0):
                    s4_res["warning"] = "YES"
                    level = "CRITICAL"
                elif in_ego_lane and s4_res["warning"] == "YES" and closing_mps > 0.5:
                    if (s4_res["ttc_s"] is not None and s4_res["ttc_s"] <= 2.0) or dist_m <= 6.0:
                        level = "CRITICAL"

            # Anti-flicker confirmation for live video (bypass immediately for imminent hazards or blinker conflict)
            if is_live_video and track_key is not None and track_key in self._prev_tracks:
                if s4_res["warning"] == "YES":
                    cur_streak = prev_warn_streak + 1
                    self._prev_tracks[track_key]["warn_streak"] = cur_streak
                    if (not blinker_conflict) and dist_m > 5.0 and cur_streak < 2:
                        s4_res["warning"] = "NO"
                        level = "SAFE"
                else:
                    self._prev_tracks[track_key]["warn_streak"] = 0

            target_entry = {
                **det,
                "side": effective_side,
                "distance_m": round(dist_m, 2),
                "closing_mps": round(closing_mps, 2),
                "velocity_estimated": velocity_estimated,
                "width_m": w_m,
                "height_m": h_m,
                "ttc_s": s4_res["ttc_s"],
                "ai_risk_pct": s4_res["ai_risk_pct"],
                "s4_warning": s4_res["warning"],
                "alert_level": level,
                "blinker_conflict": blinker_conflict,
                "in_ego_lane": in_ego_lane,
            }
            if s4_res["warning"] == "YES" or ((in_ego_lane or in_blindspot_side) and dist_m <= 15.0):
                drawn_targets.append(target_entry)
                fused_targets.append(target_entry)

        # Aggregate 4 directional warning lights strictly from active WARNING/CRITICAL targets
        zone_alerts = {"front": False, "rear": False, "left": False, "right": False}
        for t in fused_targets:
            if t["s4_warning"] == "YES":
                if t["side"] == "Trái":
                    zone_alerts["left"] = True
                elif t["side"] == "Phải":
                    zone_alerts["right"] = True
                elif t["side"] == "Sau":
                    zone_alerts["rear"] = True
                else:
                    zone_alerts["front"] = True

        fused_targets.sort(key=risk_sort_key)
        top = fused_targets[0] if fused_targets else None
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        has_right_dropoff = has_right_dropoff or any(
            t["side"] == "Phải" and "Người đi bộ" in t["label"] and t["distance_m"] <= 9.0
            for t in drawn_targets
        )
        has_side_parked_car = any(
            "Ô tô" in t["label"] and t["distance_m"] <= 6.0 and abs(t["closing_mps"]) <= 0.5
            for t in drawn_targets
        )
        suggested_mode = "door_open" if (
            drive_mode == "door_open"
            or ego_speed_kmh < 5.0
            or cam_res.get("ego_door_open_hint")
            or has_right_dropoff
            or (camera_mount == "dual_side" and has_side_parked_car)
        ) else drive_mode

        out = {
            **cam_res,
            "fused_targets": fused_targets,
            "zone_alerts": zone_alerts,
            "overall_level": top["alert_level"] if top else "SAFE",
            "warning": top["s4_warning"] if top else "NO",
            "top_ttc_s": top["ttc_s"] if top else None,
            "top_ai_risk_pct": top["ai_risk_pct"] if top else 0.0,
            "s4_mode": "Hybrid (TTC + MLP)" if self.s4.model is not None else "Physics TTC",
            "suggested_drive_mode": suggested_mode,
            "pipeline_ms": total_ms,
        }
        if return_image and cam_res.get("annotated_image"):
            out["annotated_image"] = self._draw_fused_annotations(cam_res["annotated_image"], drawn_targets, camera_mount=camera_mount)
        return out
