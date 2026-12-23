"""Service S4: Hybrid Collision Warning (Physics TTC + Trained MLP Risk Classifier).

Combines:
1. Physics-based Time-To-Collision (TTC) safety guarantee.
2. Lightweight PyTorch MLP trained on vehicle telemetry features (< 1 ms inference).
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn

VEHICLE_TYPE_ID = {
    "Ô tô": 0,
    "Xe máy": 1,
    "Xe đạp": 2,
    "Xe ba gác": 3,
    "Người đi bộ": 2,
    "Ô tô (Bus)": 4,
    "Ô tô (Tải)": 4,
}


class CollisionMLP(nn.Module):
    """Lightweight 3-layer MLP for sub-millisecond collision risk scoring."""

    def __init__(self, in_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def compute_ttc(distance_m: float, closing_speed_mps: float) -> float:
    """Compute Time-To-Collision (seconds). Returns inf if vehicles are diverging."""
    if closing_speed_mps <= 0.2:
        return float("inf")
    return round(max(0.0, float(distance_m)) / float(closing_speed_mps), 2)


def is_heavy_vehicle(vehicle_type: str, width_m: float) -> bool:
    vt = str(vehicle_type)
    return (float(width_m) >= 2.15) or ("Tải" in vt) or ("Bus" in vt)


def compute_physics_risk(
    distance_m: float,
    ego_speed_mps: float,
    closing_speed_mps: float,
    rel_angle_deg: float,
    vehicle_type: str,
    width_m: float,
    ttc_threshold_s: float = 3.0,
    critical_dist_m: float = 10.0,
):
    """Zone-aware physics safety check distinguishing front, side blind spot, and rear.

    Returns dict with keys: physics_risk, ai_allowed, ttc, is_heavy, zone.
    """
    dist = max(0.0, float(distance_m))
    ego_v = max(0.0, float(ego_speed_mps))
    closing_v = float(closing_speed_mps)
    angle = abs(float(rel_angle_deg))
    ttc = compute_ttc(dist, closing_v)
    heavy = is_heavy_vehicle(vehicle_type, width_m)

    if angle <= 55.0:
        zone = "front"
        bumper_dist = 8.0 if heavy else 6.0
        if closing_v > 0.2:
            approaching_close = bumper_dist + (2.0 if closing_v >= 2.0 else 0.0)
            physics_risk = (ttc <= ttc_threshold_s) or (dist <= approaching_close)
            ai_allowed = True
        else:
            # Target ahead is matching speed or pulling away: only warn if bumper-to-bumper
            dynamic_bumper = min(10.0 if heavy else 8.0, max(bumper_dist, ego_v * 0.45)) if ego_v >= 1.5 else 4.0
            physics_risk = dist <= dynamic_bumper
            ai_allowed = dist <= (dynamic_bumper + 3.0)
    elif angle >= 145.0:
        zone = "rear"
        rear_close_dist = 8.0 if heavy else 6.0
        if closing_v > 0.5:
            physics_risk = (ttc <= ttc_threshold_s) or (dist <= rear_close_dist)
            ai_allowed = True
        else:
            # Rear vehicle is dropping behind: do not trigger false alarms
            physics_risk = (dist <= rear_close_dist) and (closing_v >= -1.5)
            ai_allowed = False
    else:
        zone = "side"
        side_zone_dist = max(float(critical_dist_m), 12.0 if heavy else 10.0)
        receding_fast = closing_v < -2.5
        if receding_fast and dist > 4.5:
            physics_risk = False
            ai_allowed = False
        else:
            # Side blind spot stays active when matching speed (closing_v ~ 0) inside adjacent zone
            in_side_zone = dist <= side_zone_dist
            fast_closing_rear_quarter = (closing_v > 0.5) and (ttc <= ttc_threshold_s) and (dist <= 30.0)
            physics_risk = in_side_zone or fast_closing_rear_quarter
            ai_allowed = (not receding_fast) or (dist <= side_zone_dist)

    return {
        "physics_risk": bool(physics_risk),
        "ai_allowed": bool(ai_allowed),
        "ttc": ttc,
        "is_heavy": heavy,
        "zone": zone,
    }


def extract_features(distance_m, ego_speed_mps, closing_speed_mps, rel_angle_deg, vehicle_type, width_m, height_m):
    v_id = VEHICLE_TYPE_ID.get(vehicle_type, 0) / 4.0
    return np.array([
        min(1.0, max(0.0, float(distance_m)) / 60.0),
        min(1.0, max(0.0, float(ego_speed_mps)) / 35.0),
        np.clip(float(closing_speed_mps) / 25.0, -1.0, 1.0),
        min(1.0, abs(float(rel_angle_deg)) / 180.0),
        v_id,
        min(1.0, max(0.0, float(width_m)) / 2.5),
        min(1.0, max(0.0, float(height_m)) / 2.8),
    ], dtype=np.float32)


def risk_sort_key(item: dict):
    """Prioritize CRITICAL > WARNING > SAFE, then urgent TTC (<= 3s), then nearest distance."""
    level = item.get("alert_level")
    if level is None:
        level = "WARNING" if item.get("s4_warning") == "YES" else "SAFE"
    sev = 0 if level == "CRITICAL" else (1 if level == "WARNING" else 2)
    ttc = item.get("ttc_s")
    dist = float(item.get("distance_m", 999.0))
    has_urgent_ttc = 0 if (ttc is not None and float(ttc) <= 3.0) else 1
    urgency = float(ttc) if has_urgent_ttc == 0 else dist
    return (sev, has_urgent_ttc, urgency, dist)


class HybridCollisionS4:
    """Hybrid S4 decision engine: zone-aware physics envelope + MLP risk classifier."""

    def __init__(self, model_path=None, ttc_threshold_s=3.0, critical_dist_m=10.0):
        default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "collision_s4_mlp.pt")
        self.model_path = model_path or default_path
        self.ttc_threshold_s = ttc_threshold_s
        self.critical_dist_m = critical_dist_m
        self.model = None
        self.load_model()

    def load_model(self):
        if os.path.isfile(self.model_path):
            m = CollisionMLP()
            m.load_state_dict(torch.load(self.model_path, map_location="cpu", weights_only=True))
            m.eval()
            self.model = m

    def evaluate(self, distance_m, ego_speed_mps, closing_speed_mps, rel_angle_deg, vehicle_type, width_m, height_m):
        t0 = time.perf_counter()
        phys = compute_physics_risk(
            distance_m=distance_m,
            ego_speed_mps=ego_speed_mps,
            closing_speed_mps=closing_speed_mps,
            rel_angle_deg=rel_angle_deg,
            vehicle_type=vehicle_type,
            width_m=width_m,
            ttc_threshold_s=self.ttc_threshold_s,
            critical_dist_m=self.critical_dist_m,
        )
        ttc = phys["ttc"]
        physics_risk = phys["physics_risk"]
        ai_allowed = phys["ai_allowed"]

        if self.model is not None:
            feat = extract_features(distance_m, ego_speed_mps, closing_speed_mps, rel_angle_deg, vehicle_type, width_m, height_m)
            with torch.inference_mode():
                ai_prob = float(self.model(torch.from_numpy(feat).unsqueeze(0)).item())
        else:
            # Physics-calibrated fallback probability when MLP weights are not yet trained
            if not ai_allowed and not physics_risk:
                ai_prob = 0.0
            else:
                dist_term = max(0.0, 1.0 - float(distance_m) / 40.0)
                ttc_term = 1.0 if ttc <= self.ttc_threshold_s else max(0.0, 1.0 - ttc / 8.0)
                ai_prob = round(min(0.99, 0.45 * dist_term + 0.55 * ttc_term), 3)

        ai_triggered = bool(ai_allowed and ai_prob >= 0.5)
        warning = "YES" if (physics_risk or ai_triggered) else "NO"

        crit_dist = 5.0 if phys["is_heavy"] else 4.0
        crit_ttc = min(1.8, float(self.ttc_threshold_s))
        is_critical = (warning == "YES") and (
            (np.isfinite(ttc) and float(closing_speed_mps) > 0.5 and ttc <= crit_ttc)
            or (float(distance_m) <= crit_dist and float(closing_speed_mps) >= -1.0)
        )
        alert_level = "CRITICAL" if is_critical else ("WARNING" if warning == "YES" else "SAFE")
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "warning": warning,
            "alert_level": alert_level,
            "ttc_s": ttc if np.isfinite(ttc) else None,
            "ai_risk_pct": round(ai_prob * 100.0, 1),
            "physics_triggered": bool(physics_risk),
            "ai_triggered": bool(ai_triggered),
            "s4_mode": "Hybrid (TTC + MLP)" if self.model is not None else "Physics TTC",
            "s4_infer_ms": infer_ms,
        }
