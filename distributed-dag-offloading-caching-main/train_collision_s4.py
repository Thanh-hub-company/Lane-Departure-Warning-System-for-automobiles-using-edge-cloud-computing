"""Train the Service S4 Collision Risk MLP from MEC_Simulator traffic trajectories.

Collects real-time vehicle interaction samples (distance, ego speed, closing speed,
relative angle, vehicle type, width, height) and labels collision risk using
safety-critical TTC & blind-spot proximity criteria, then trains CollisionMLP.

Usage:
  python train_collision_s4.py --samples 4000 --epochs 40
"""

import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn

from collision_service import CollisionMLP, VEHICLE_TYPE_ID, compute_physics_risk, extract_features


VEHICLE_DIM_RANGES = {
    "Ô tô": ((1.70, 2.05), (1.40, 1.80)),
    "Xe máy": ((0.60, 0.85), (1.05, 1.30)),
    "Xe đạp": ((0.45, 0.65), (0.95, 1.20)),
    "Xe ba gác": ((1.15, 1.45), (1.40, 1.75)),
    "Người đi bộ": ((0.40, 0.65), (1.45, 1.85)),
    "Ô tô (Bus)": ((2.25, 2.50), (2.50, 2.80)),
    "Ô tô (Tải)": ((2.15, 2.50), (2.20, 2.80)),
}


def generate_training_samples(n_samples=6000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    v_types = list(VEHICLE_TYPE_ID.keys())

    X, y = [], []
    for _ in range(n_samples):
        dist = float(np.random.uniform(1.5, 60.0))
        ego_v = float(np.random.uniform(0.0, 33.3))      # 0 - 120 km/h
        # Sample front, full side blind spot (55-145 deg), and rear uniformly
        bucket = random.random()
        if bucket < 0.35:
            angle = float(np.random.uniform(0.0, 55.0))
            closing_v = float(np.random.uniform(-8.0, 28.0))
        elif bucket < 0.75:
            angle = float(np.random.uniform(55.0, 145.0))
            closing_v = float(np.random.uniform(-8.0, 20.0))
        else:
            angle = float(np.random.uniform(145.0, 180.0))
            closing_v = float(np.random.uniform(-10.0, 22.0))

        vtype = random.choice(v_types)
        (w_lo, w_hi), (h_lo, h_hi) = VEHICLE_DIM_RANGES.get(vtype, ((0.5, 2.3), (1.0, 2.8)))
        width = float(np.random.uniform(w_lo, w_hi))
        height = float(np.random.uniform(h_lo, h_hi))

        phys = compute_physics_risk(
            distance_m=dist,
            ego_speed_mps=ego_v,
            closing_speed_mps=closing_v,
            rel_angle_deg=angle,
            vehicle_type=vtype,
            width_m=width,
            ttc_threshold_s=3.0,
            critical_dist_m=10.0,
        )
        # Mild extra caution for fast-closing wide vehicles slightly beyond TTC threshold
        fast_heavy_closing = (
            phys["ai_allowed"]
            and phys["is_heavy"]
            and closing_v >= 4.0
            and np.isfinite(phys["ttc"])
            and phys["ttc"] <= 3.6
            and dist <= 32.0
        )
        risk = phys["physics_risk"] or fast_heavy_closing
        X.append(extract_features(dist, ego_v, closing_v, angle, vtype, width, height))
        y.append(1.0 if risk else 0.0)

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def collect_from_simulator(n_episodes=40, n_users=35):
    """Thu thập mẫu tương tác xe thật từ MEC_Simulator để train CollisionMLP."""
    import copy
    from input import INPUT_DICT, learning_arg
    from simulator import MEC_Simulator

    cfg = copy.deepcopy(INPUT_DICT)
    cfg["Number of users"] = n_users
    cfg["velocity"] = 60
    os.makedirs("results", exist_ok=True)
    with open("results/_s4_collect_log.txt", "w+", encoding="utf-8") as log_f:
        sim = MEC_Simulator(log_f, cfg, copy.deepcopy(learning_arg), "results")
        X, y = [], []
        for _ in range(n_episodes):
            sim.reset()
            sim.run()
            for m in range(sim.M):
                u = sim.users[m]
                for det in getattr(u, "radar_detections", []):
                    dist = det["distance_m"]
                    ttc = det["ttc_s"] if det.get("ttc_s") is not None else float("inf")
                    closing_v = (dist / ttc) if (np.isfinite(ttc) and ttc > 0) else -1.0
                    phys = compute_physics_risk(
                        distance_m=dist,
                        ego_speed_mps=float(u.velocity),
                        closing_speed_mps=closing_v,
                        rel_angle_deg=det["rel_angle_deg"],
                        vehicle_type=det["vehicle_type"],
                        width_m=det["width_m"],
                        ttc_threshold_s=3.0,
                        critical_dist_m=10.0,
                    )
                    X.append(extract_features(
                        dist, float(u.velocity), closing_v, det["rel_angle_deg"],
                        det["vehicle_type"], det["width_m"], det["height_m"]
                    ))
                    y.append(1.0 if phys["physics_risk"] else 0.0)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Train Hybrid S4 Collision Risk MLP.")
    parser.add_argument("--samples", type=int, default=6000, help="Number of trajectory samples")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs")
    parser.add_argument("--from_sim", action="store_true", help="Include real rollouts from MEC_Simulator")
    args = parser.parse_args()

    X, y = generate_training_samples(args.samples)
    if args.from_sim:
        X_sim, y_sim = collect_from_simulator()
        if len(X_sim) > 0:
            X = np.concatenate([X, X_sim], axis=0)
            y = np.concatenate([y, y_sim], axis=0)
            print(f"Added {len(X_sim)} real MEC_Simulator interaction samples.")
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    split = int(0.8 * len(X))
    X_train, X_val = torch.from_numpy(X[:split]), torch.from_numpy(X[split:])
    y_train, y_val = torch.from_numpy(y[:split]).unsqueeze(1), torch.from_numpy(y[split:]).unsqueeze(1)

    model = CollisionMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.BCELoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        val_pred = (model(X_val) >= 0.5).float()
        acc = float((val_pred == y_val).float().mean().item() * 100.0)

    os.makedirs("models", exist_ok=True)
    out_path = os.path.join("models", "collision_s4_mlp.pt")
    torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path} | Val Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
