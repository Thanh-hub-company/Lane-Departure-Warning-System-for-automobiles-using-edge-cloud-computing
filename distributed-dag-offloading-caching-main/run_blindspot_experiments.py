"""Batch experiment runner & plotter for the Blind-Spot Warning Edge-Cloud system.

Compares 4 offloading strategies:
  1. nearest_server                (Nearest RSU only)
  2. nearest_server_with_spillover (Nearest RSU -> spillover to next server if busy)
  3. nearest_with_service          (Greedy service-cache-aware selection)
  4. blindspot_queue_aware_DQN     (Proposed RL + Queue/Mobility-aware + Dynamic Caching)

Usage:
  python run_blindspot_experiments.py --quick
  python run_blindspot_experiments.py --episodes 500
"""

import argparse
import copy
import json
import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from input import INPUT_DICT, learning_arg
from simulator import MEC_Simulator

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ALGORITHMS = [
    ("nearest_server", "Nearest-Server"),
    ("nearest_server_with_spillover", "Nearest + Busy Spillover"),
    ("nearest_with_service", "Greedy (Cache-Aware)"),
    ("blindspot_queue_aware_DQN", "Queue-Aware DQN"),
    ("blindspot_ddqn", "Proposed (Double Dueling DQN)"),
]


def run_scenario(alg, n_users, velocity_kmh, n_episodes, seed=30, output_dir="results/blindspot_plots"):
    """Run a single simulation scenario and return aggregated metrics."""
    cfg = copy.deepcopy(INPUT_DICT)
    cfg["alg"] = alg
    cfg["Number of users"] = n_users
    cfg["velocity"] = velocity_kmh
    cfg["Number of episodes"] = n_episodes
    cfg["seed"] = seed

    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, f"sim_{alg}_u{n_users}_v{velocity_kmh}.txt")

    with open(log_path, "w+", encoding="utf-8") as log_file:
        sim = MEC_Simulator(
            outputfile=log_file,
            Input_dict=cfg,
            learning_arguments=copy.deepcopy(learning_arg),
            filename_png=output_dir,
        )
        for m in range(sim.M):
            sim.users[m].setpos0()

        ep_avg_latencies = []
        ep_safety_rates = []
        ep_handovers = []
        ep_early_exits = []
        comp_shares, trans_shares, serv_shares, wait_shares = [], [], [], []

        for _ in range(n_episodes):
            sim.reset()
            _, finish_times, _ = sim.run()

            ep_avg_latencies.append(float(np.mean(finish_times)))
            met = [1.0 if sim.users[m].deadline_met else 0.0 for m in range(sim.M)]
            ho = [sim.users[m].handover_count for m in range(sim.M)]
            ee = [1.0 if sim.users[m].early_exited else 0.0 for m in range(sim.M)]

            ep_safety_rates.append(float(np.mean(met) * 100.0))
            ep_handovers.append(float(np.mean(ho)))
            ep_early_exits.append(float(np.mean(ee) * 100.0))

            comp_shares.append(float(sim.computing_share))
            trans_shares.append(float(sim.data_transfer_share))
            serv_shares.append(float(sim.service_share))
            wait_shares.append(float(sim.waiting_share))

    tail = max(1, min(50, n_episodes // 3))
    return {
        "latency_curve": ep_avg_latencies,
        "safety_curve": ep_safety_rates,
        "avg_latency": float(np.mean(ep_avg_latencies[-tail:])),
        "safety_rate": float(np.mean(ep_safety_rates[-tail:])),
        "avg_handovers": float(np.mean(ep_handovers[-tail:])),
        "early_exit_rate": float(np.mean(ep_early_exits[-tail:])),
        "shares": {
            "computing": float(np.mean(comp_shares[-tail:])),
            "transfer": float(np.mean(trans_shares[-tail:])),
            "service": float(np.mean(serv_shares[-tail:])),
            "waiting": float(np.mean(wait_shares[-tail:])),
        },
    }


def moving_average(values, window=20):
    arr = np.asarray(values, dtype=float)
    out = []
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out.append(float(np.mean(arr[start:i + 1])))
    return out


def plot_convergence(conv_results, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for alg, label in ALGORITHMS:
        res = conv_results[alg]
        ax1.plot(moving_average(res["latency_curve"]), label=label, linewidth=1.8)
        ax2.plot(moving_average(res["safety_curve"]), label=label, linewidth=1.8)

    ax1.axhline(y=3.0, color="red", linestyle="--", linewidth=1.2, label="Hard Limit (3.0s)")
    ax1.set_title("Avg. Blind-Spot Completion Time")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Latency (s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Safety Compliance Rate (< 3.0s)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Compliance Rate (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp1_convergence.png"), dpi=150)
    plt.close(fig)


def plot_sweep(sweep_results, x_vals, x_label, filename, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for alg, label in ALGORITHMS:
        lats = [sweep_results[str(x)][alg]["avg_latency"] for x in x_vals]
        safs = [sweep_results[str(x)][alg]["safety_rate"] for x in x_vals]
        ax1.plot(x_vals, lats, marker="o", label=label, linewidth=1.8)
        ax2.plot(x_vals, safs, marker="s", label=label, linewidth=1.8)

    ax1.axhline(y=3.0, color="red", linestyle="--", linewidth=1.2, label="Hard Limit (3.0s)")
    ax1.set_title(f"Avg. Completion Time vs. {x_label}")
    ax1.set_xlabel(x_label)
    ax1.set_ylabel("Latency (s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title(f"Safety Compliance (< 3.0s) vs. {x_label}")
    ax2.set_xlabel(x_label)
    ax2.set_ylabel("Compliance Rate (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close(fig)


def plot_latency_breakdown(conv_results, out_dir):
    labels = [label for _, label in ALGORITHMS]
    comp = [conv_results[alg]["shares"]["computing"] for alg, _ in ALGORITHMS]
    trans = [conv_results[alg]["shares"]["transfer"] for alg, _ in ALGORITHMS]
    serv = [conv_results[alg]["shares"]["service"] for alg, _ in ALGORITHMS]
    wait = [conv_results[alg]["shares"]["waiting"] for alg, _ in ALGORITHMS]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x, comp, label="Computing")
    ax.bar(x, trans, bottom=comp, label="Data Transfer")
    b2 = np.array(comp) + np.array(trans)
    ax.bar(x, serv, bottom=b2, label="Service Loading")
    b3 = b2 + np.array(serv)
    ax.bar(x, wait, bottom=b3, label="Waiting")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Latency Share (%)")
    ax.set_title("Latency Component Breakdown (Blind-Spot Warning DAG)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp4_latency_breakdown.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run Blind-Spot Warning Edge-Cloud experiments.")
    parser.add_argument("--episodes", type=int, default=300, help="Episodes per scenario")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test run (30 episodes)")
    parser.add_argument("--out", type=str, default="results/blindspot_plots", help="Output directory")
    args = parser.parse_args()

    n_episodes = 30 if args.quick else args.episodes
    user_list = [10, 20, 30] if args.quick else [10, 20, 30, 40, 50]
    vel_list = [20, 50, 90] if args.quick else [20, 50, 80, 120]

    os.makedirs(args.out, exist_ok=True)
    all_results = {"convergence": {}, "users_sweep": {}, "velocity_sweep": {}}

    print(f"[Exp 1] Convergence (M=20, v=50 km/h, episodes={n_episodes})")
    for alg, label in ALGORITHMS:
        print(f"  -> Running {label}...")
        all_results["convergence"][alg] = run_scenario(alg, 20, 50, n_episodes, output_dir=args.out)

    print(f"[Exp 2] Vehicle count sweep: {user_list}")
    for u in user_list:
        all_results["users_sweep"][str(u)] = {}
        for alg, _ in ALGORITHMS:
            all_results["users_sweep"][str(u)][alg] = run_scenario(alg, u, 50, n_episodes, output_dir=args.out)

    print(f"[Exp 3] Velocity sweep (km/h): {vel_list}")
    for v in vel_list:
        all_results["velocity_sweep"][str(v)] = {}
        for alg, _ in ALGORITHMS:
            all_results["velocity_sweep"][str(v)][alg] = run_scenario(alg, 20, v, n_episodes, output_dir=args.out)

    json_path = os.path.join(args.out, "blindspot_experiments.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    plot_convergence(all_results["convergence"], args.out)
    plot_sweep(all_results["users_sweep"], user_list, "Number of Vehicles", "exp2_users_sweep.png", args.out)
    plot_sweep(all_results["velocity_sweep"], vel_list, "Vehicle Velocity (km/h)", "exp3_velocity_sweep.png", args.out)
    plot_latency_breakdown(all_results["convergence"], args.out)

    print(f"Done! Results & plots saved in: {args.out}")


if __name__ == "__main__":
    main()
