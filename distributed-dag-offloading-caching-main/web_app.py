"""FastAPI Backend + Web Dashboard server for Blind-Spot Warning Edge-Cloud Simulation.

Run:
  python web_app.py
Then open: http://127.0.0.1:8000
"""

import base64
import copy
import os
import random
import threading
import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from camera_service import CameraS2Detector
from hardware_sensors import RealRoadFusionEngine
from input import INPUT_DICT, learning_arg
from simulator import MEC_Simulator

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

OBJECT_PROFILES = {
    "car": {"label": "Ô tô", "width_m": (1.75, 2.05), "height_m": (1.45, 1.80)},
    "motorbike": {"label": "Xe máy", "width_m": (0.65, 0.85), "height_m": (1.05, 1.25)},
    "bicycle": {"label": "Xe đạp", "width_m": (0.45, 0.60), "height_m": (0.95, 1.15)},
    "three_wheeler": {"label": "Xe ba gác", "width_m": (1.20, 1.45), "height_m": (1.40, 1.75)},
}

app = FastAPI(title="Blind-Spot Warning Edge-Cloud Simulator")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SimConfig(BaseModel):
    alg: str = "blindspot_ddqn"
    n_users: int = 20
    velocity: float = 50.0
    rsu_coverage_radius: float = 300.0
    early_exit_enabled: bool = True
    seed: int = 30


class SimulationSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.sim = None
        self._log_file = None
        self.episode = 0
        self.config = SimConfig()
        self.last_snapshot = None
        self.init_sim(self.config)

    def init_sim(self, cfg: SimConfig):
        with self.lock:
            self.config = cfg
            self.episode = 0
            d = copy.deepcopy(INPUT_DICT)
            d["alg"] = cfg.alg
            d["Number of users"] = cfg.n_users
            d["velocity"] = cfg.velocity
            d["rsu_coverage_radius"] = cfg.rsu_coverage_radius
            d["early_exit_enabled"] = cfg.early_exit_enabled
            d["seed"] = cfg.seed

            random.seed(cfg.seed)
            np.random.seed(cfg.seed)

            os.makedirs("results", exist_ok=True)
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except Exception:
                    pass
            self._log_file = open("results/web_sim_log.txt", "w+", encoding="utf-8")
            self.sim = MEC_Simulator(
                outputfile=self._log_file,
                Input_dict=d,
                learning_arguments=copy.deepcopy(learning_arg),
                filename_png="results",
            )
            for m in range(self.sim.M):
                self.sim.users[m].setpos0()
            self.last_snapshot = self._build_snapshot(ran_step=False)
            return self.last_snapshot

    def step_sim(self):
        with self.lock:
            if self.sim is None:
                self.init_sim(self.config)
            self.sim.reset()
            self.sim.run()
            self.episode += 1
            self.last_snapshot = self._build_snapshot(ran_step=True)
            return self.last_snapshot

    def _build_snapshot(self, ran_step: bool):
        sim = self.sim
        servers = []
        for sid in range(sim.S):
            s = sim.servers[sid]
            svc_names = sim.input_dict.get("service_short_names", {})
            active_svcs = [int(q) for q in s.services if q > 0]
            servers.append({
                "id": s.id,
                "pos": [float(s.pos[0]), float(s.pos[1])],
                "load": round(float(s.load), 2),
                "base_load": round(float(s.base_load), 2),
                "dynamic_load": round(float(s.dynamic_load), 2),
                "frequency_ghz": round(float(s.frequency) / 1e9, 2),
                "is_busy": bool(s.is_busy()),
                "estimated_wait_ms": round(float(s.estimated_wait_time()) * 1000.0, 1),
                "services": active_svcs,
                "services_named": [svc_names.get(q, f"S{q}") for q in active_svcs],
                "cloud_events": list(getattr(s, "cloud_events", [])),
            })

        vehicles = []
        latencies = []
        safety_hits = []
        handover_total = 0
        early_exits = 0

        for m in range(sim.M):
            u = sim.users[m]
            ft = float(u.finish_time_of_application) if ran_step and np.isfinite(u.finish_time_of_application) else 0.0
            if ran_step:
                latencies.append(ft)
                safety_hits.append(1.0 if u.deadline_met else 0.0)
                handover_total += int(u.handover_count)
                if u.early_exited:
                    early_exits += 1

            # Extract per-service task execution info
            task_list = []
            source_tasks = u.done_tasks if ran_step and u.done_tasks else u.tasks_init
            for tid in sorted(source_tasks.keys(), key=lambda k: int(k)):
                t = source_tasks[tid]
                assigned = getattr(t, "assigned_server", -1)
                task_list.append({
                    "task_number": str(t.task_number),
                    "service": int(t.service),
                    "service_name": getattr(t, "service_name", f"S{t.service}"),
                    "assigned_server": int(assigned) if assigned is not None else -1,
                    "computing_ms": round(float(t.result.computing_latency) * 1000.0, 1) if ran_step else 0.0,
                    "transfer_ms": round(float(t.result.data_transfer_latency) * 1000.0, 1) if ran_step else 0.0,
                    "service_ms": round(float(t.result.service_latency) * 1000.0, 1) if ran_step else 0.0,
                    "waiting_ms": round(float(t.result.waiting_latency) * 1000.0, 1) if ran_step else 0.0,
                    "finish_ms": round(float(t.result.finish_time) * 1000.0, 1) if ran_step else 0.0,
                })

            # Lấy kết quả quét Radar vật lý + Đánh giá va chạm Hybrid S4 (TTC + AI)
            detections = getattr(u, "radar_detections", [])
            s4_res = getattr(u, "s4_result", {"warning": "NO", "ttc_s": None, "ai_risk_pct": 0.0, "s4_mode": "Hybrid"})
            warning_yes = bool(ran_step and len(detections) > 0)
            if warning_yes:
                top_target = detections[0]
                ttc_str = f", TTC={top_target['ttc_s']}s" if top_target.get("ttc_s") is not None else ""
                status_tag = "" if top_target.get("s4_warning") == "YES" else " [An toàn]"
                det_obj = f"{top_target['vehicle_type']} (Xe #{top_target['target_id']} - {top_target['side']}, {top_target['distance_m']}m{ttc_str}, AI Risk {top_target.get('ai_risk_pct', 0)}%){status_tag}"
                w_m, h_m = top_target["width_m"], top_target["height_m"]
            else:
                det_obj = "Không có vật trong điểm mù"
                w_m, h_m = 0.0, 0.0

            vehicles.append({
                "id": u.id,
                "pos": [float(u.pos[0]), float(u.pos[1])],
                "direction": str(u.direction),
                "heading_rad": float(u.heading_angle_rad()),
                "vehicle_type": getattr(u, "vehicle_type", "Ô tô"),
                "velocity_kmh": round(float(sim.velocity), 1),
                "nearest_server": int(u.nearest_server),
                "next_edge_server": int(u.next_edge_server) if u.next_edge_server is not None else int(u.nearest_server),
                "connection_status": str(u.connection_status),
                "in_rsu_coverage": bool(u.in_rsu_coverage),
                "handover_count": int(u.handover_count),
                "finish_time": round(ft, 4),
                "deadline_met": bool(u.deadline_met) if ran_step else True,
                "early_exited": bool(u.early_exited) if ran_step else False,
                "warning": s4_res["warning"] if ran_step else "NO",
                "zone_alerts": getattr(u, "zone_alerts", {"front": False, "rear": False, "left": False, "right": False}) if ran_step else {"front": False, "rear": False, "left": False, "right": False},
                "s4_ttc_s": s4_res.get("ttc_s"),
                "s4_ai_risk_pct": s4_res.get("ai_risk_pct", 0.0),
                "s4_mode": s4_res.get("s4_mode", "Hybrid"),
                "detected_object": det_obj,
                "size_width_m": w_m,
                "size_height_m": h_m,
                "radar_detections": detections,
                "tasks": task_list,
            })

        metrics = {
            "episode": self.episode,
            "alg": self.config.alg,
            "avg_latency": round(float(np.mean(latencies)), 4) if latencies else 0.0,
            "safety_rate": round(float(np.mean(safety_hits) * 100.0), 1) if safety_hits else 100.0,
            "total_handovers": handover_total,
            "early_exit_rate": round((early_exits / max(1, sim.M)) * 100.0, 1) if ran_step else 0.0,
            "shares": {
                "computing": round(float(getattr(sim, "computing_share", 0.0)), 3),
                "transfer": round(float(getattr(sim, "data_transfer_share", 0.0)), 3),
                "service": round(float(getattr(sim, "service_share", 0.0)), 3),
                "waiting": round(float(getattr(sim, "waiting_share", 0.0)), 3),
            },
        }

        return {
            "ran_step": ran_step,
            "world": {
                "xlim": float(sim.xlim),
                "ylim": float(sim.ylim),
                "street_width": float(sim.street_width),
                "street_positions_x": [float(x) for x in sim.street_positions_x],
                "street_positions_y": [float(y) for y in sim.street_positions_y],
                "rsu_coverage_radius": float(sim.rsu_coverage_radius),
                "max_blindspot_latency": float(sim.input_dict.get("max_blindspot_latency", 3.0)),
                "radar_range_m": float(sim.input_dict.get("radar_range_m", 60.0)),
                "radar_min_angle_deg": float(sim.input_dict.get("radar_blindspot_min_angle_deg", 60.0)),
                "radar_max_angle_deg": float(sim.input_dict.get("radar_blindspot_max_angle_deg", 170.0)),
            },
            "servers": servers,
            "vehicles": vehicles,
            "metrics": metrics,
        }


session = SimulationSession()
camera_detector = CameraS2Detector()
camera_detector.warmup_async()
road_fusion = RealRoadFusionEngine(camera_detector)


class CameraFrameRequest(BaseModel):
    image_base64: str
    ego_speed_kmh: float = 50.0
    left_blinker: bool = False
    right_blinker: bool = False
    drive_mode: str = "normal"
    radar_distance_m: float = None
    radar_closing_mps: float = None
    return_image: bool = True
    camera_mount: str = "dual_side"
    frame_ts_ms: float = None


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#0f172a"/><circle cx="32" cy="32" r="16" fill="#38bdf8"/></svg>'
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/state")
def get_state():
    return session.last_snapshot


@app.post("/api/init")
def init_simulation(cfg: SimConfig):
    return session.init_sim(cfg)


@app.post("/api/step")
def step_simulation():
    return session.step_sim()


def _finalize_camera_result(result: dict):
    snap = session.last_snapshot
    if snap and snap.get("ran_step") and snap.get("vehicles"):
        v0 = snap["vehicles"][0]
        result["edge_server"] = f"S{v0['nearest_server']}"
        result["sim_network_ms"] = round(v0["finish_time"] * 1000.0, 1)
    else:
        result["edge_server"] = "On-Board Edge"
        result["sim_network_ms"] = 0.0
    result["total_e2e_s"] = round((result.get("pipeline_ms", result["inference_ms"]) + result["sim_network_ms"]) / 1000.0, 3)
    return result


@app.post("/api/camera/reset")
def reset_camera_tracks():
    road_fusion.reset_tracks()
    return {"ok": True}


@app.post("/api/camera/detect")
def detect_camera_frame(req: CameraFrameRequest):
    raw = req.image_base64.split(",", 1)[-1]
    image_bytes = base64.b64decode(raw)
    result = road_fusion.process_frame(
        image_bytes=image_bytes,
        ego_speed_kmh=req.ego_speed_kmh,
        left_blinker=req.left_blinker,
        right_blinker=req.right_blinker,
        drive_mode=req.drive_mode,
        radar_distance_m=req.radar_distance_m,
        radar_closing_mps=req.radar_closing_mps,
        return_image=req.return_image,
        camera_mount=req.camera_mount,
        frame_ts_ms=req.frame_ts_ms,
    )
    return _finalize_camera_result(result)


@app.post("/api/camera/detect_bin")
async def detect_camera_frame_bin(
    request: Request,
    ego_speed_kmh: float = 50.0,
    left_blinker: bool = False,
    right_blinker: bool = False,
    drive_mode: str = "normal",
    return_image: bool = False,
    camera_mount: str = "dual_side",
    frame_ts_ms: float = None,
):
    image_bytes = await request.body()
    result = await run_in_threadpool(
        road_fusion.process_frame,
        image_bytes=image_bytes,
        ego_speed_kmh=ego_speed_kmh,
        left_blinker=left_blinker,
        right_blinker=right_blinker,
        drive_mode=drive_mode,
        return_image=return_image,
        camera_mount=camera_mount,
        frame_ts_ms=frame_ts_ms,
    )
    return _finalize_camera_result(result)


if __name__ == "__main__":
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)
