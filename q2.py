from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

# ============================================================================
# CONSTANTS
# ============================================================================

INITIAL_K = 4
K_VALUES = [2, 3, 4, 5]
FINAL_K = 3
T_MAX = 12

CLUSTER_COLOURS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple"]

BASE_OUTPUT_PATH = Path("output/q2")

# ============================================================================
# DATA LOADING
# ============================================================================

BASE_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

def load_predicted_scores() -> pd.DataFrame:
    df = pd.read_csv("output/q1/scored_notes.csv")
    df.columns = df.columns.str.strip()
    df["client_id"] = df["client_id"].astype(str).str.strip()
    df["session"] = df["session"].astype(int)
    df["score"] = df["score"].astype(int)
    return df

def load_labeled_scores() -> pd.DataFrame:
    with open("output/q1/evaluated_labeled_results.json", "r", encoding="utf-8") as f:
        records = json.load(f)

    rows = []
    for r in records:
        client_id = str(r["client_id"]).strip()
        vec = r.get("estimated_trajectory_vector", [])
        for i, score in enumerate(vec, start=1):
            rows.append({"client_id": client_id, "session": i, "score": int(score)})

    return pd.DataFrame(rows, columns=["client_id", "session", "score"])

def build_score_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    pivot = df.pivot_table(index="client_id", columns="session", values="score", aggfunc="first")
    pivot = pivot.reindex(columns=range(1, T_MAX))

    client_ids = list(pivot.index)
    matrix = pivot.values.astype(float)
    return matrix, client_ids

def compute_cumulative_trajectories(score_matrix: np.ndarray) -> np.ndarray:
    n = score_matrix.shape[0]
    trajectories = np.zeros((n, T_MAX), dtype=float)
    trajectories[:, 1:] = np.cumsum(score_matrix, axis=1)
    return trajectories

def load_data() -> Tuple[np.ndarray, List[str]]:
    df_unlabeled = load_predicted_scores()
    df_labeled = load_labeled_scores()

    df_all = pd.concat([df_unlabeled, df_labeled], ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["client_id", "session"])

    score_matrix, client_ids = build_score_matrix(df_all)
    trajectories = compute_cumulative_trajectories(score_matrix)

    return trajectories, client_ids

# ============================================================================
# 2A: CLUSTERING MODEL
# ============================================================================

def cluster_clients(features: np.ndarray, k: int) -> np.ndarray:
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    k_means = KMeans(n_clusters=k, n_init=20, random_state=42)
    return k_means.fit_predict(X)

def plot_spaghetti_plots(
    trajectories: np.ndarray,
    labels: np.ndarray,
    k: int,
    output_path: Path = BASE_OUTPUT_PATH / "spaghetti_plots.png",
) -> None:
    sessions = np.arange(1, T_MAX + 1)
    colours = CLUSTER_COLOURS

    ncols = 2
    nrows = (k + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4.5 * nrows), sharey=True)
    axes = np.array(axes).flatten()
    for ax in axes[k:]:
        ax.set_visible(False)

    for c in range(k):
        ax = axes[c]
        mask = labels == c
        cluster_trajectories = trajectories[mask]
        colour = colours[c]

        for t in cluster_trajectories:
            ax.plot(sessions, t, color=colour, alpha=0.25, linewidth=0.8)

        mean_trajectory = cluster_trajectories.mean(axis=0)
        ax.plot(sessions, mean_trajectory, color=colour, linewidth=2.5,
                label=f"Cluster {c + 1} mean")

        ax.set_title(f"Cluster {c + 1}  (n={mask.sum()})", fontsize=11)
        ax.set_xlabel("Session", fontsize=9)
        if c % 2 == 0:
            ax.set_ylabel("Cumulative Progress Score", fontsize=9)
        ax.set_xticks(sessions)
        ax.set_xticklabels([str(s) for s in sessions], fontsize=7)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Cumulative Progress Trajectories by Cluster (K={k})", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_2d(
    trajectories: np.ndarray,
    client_ids: List[str],
    k: int,
) -> None:
    print(f"\n--- 2d: Plots ---")

    labels = cluster_clients(trajectories, k)
    t_stars = compute_t_star(trajectories)
    savings_curves = compute_savings_curves(t_stars, labels, k)
    q_stars = find_q_stars(savings_curves)

    plot_t_star_distributions(t_stars, labels, k)
    plot_savings_curves(savings_curves, q_stars, k)
    plot_q_star_vs_mean_t_star(t_stars, labels, savings_curves, q_stars, k)

    total_baseline = 0
    total_optimized = 0
    for c in range(k):
        mask = labels == c
        size = mask.sum()
        mean_t = int(np.clip(round(np.mean(t_stars[mask])), 1, T_MAX))
        total_baseline += savings_curves[c, mean_t - 1] * size
        total_optimized += savings_curves[c, q_stars[c] - 1] * size

    print(f"\nTotal sessions saved (baseline):  {total_baseline:}")
    print(f"Total sessions saved (optimized): {total_optimized}")
    print(f"Delta: {total_optimized - total_baseline} sessions\n")

    df = pd.DataFrame({"client_id": client_ids, "cluster": labels + 1, "t_star": t_stars})
    df.to_csv(BASE_OUTPUT_PATH / "t_star_assignments.csv", index=False)

def run_2a(
    trajectories: np.ndarray,
    k: int,
) -> None:
    labels = cluster_clients(trajectories, k)
    plot_spaghetti_plots(trajectories, labels, k)
    
# ============================================================================
# 2B: OPTIMAL REASSESSMENT POLICY
# ============================================================================

def compute_t_star(trajectories: np.ndarray) -> np.ndarray:
    t_stars = np.full(trajectories.shape[0], T_MAX, dtype=int)
    for i, trajectory in enumerate(trajectories):
        total = trajectory[-1]
        if total == 0:
            continue
        threshold = 0.9 * total
        for t in range(T_MAX):
            if trajectory[t] >= threshold:
                t_stars[i] = t + 1
                break
    return t_stars

def compute_savings_curves(t_stars: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    Q_values = np.arange(1, T_MAX + 1)
    savings = np.zeros((k, T_MAX))
    for c in range(k):
        mask = labels == c
        cluster_t = t_stars[mask]
        for i, Q in enumerate(Q_values):
            F_c = np.mean(cluster_t <= Q)
            savings[c, i] = F_c * (T_MAX - Q)
    return savings

def find_q_stars(savings_curves: np.ndarray) -> np.ndarray:
    return np.argmax(savings_curves, axis=1) + 1

def plot_all_savings_curves(
    all_savings: dict,
    all_q_stars: dict,
    output_path: Path = BASE_OUTPUT_PATH / "all_savings_curves.png",
) -> None:
    k_values = sorted(all_savings.keys())
    ncols = 2
    nrows = (len(k_values) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5 * nrows), sharey=True)
    axes = np.array(axes).flatten()
    for ax in axes[len(k_values):]:
        ax.set_visible(False)

    Q_values = np.arange(1, T_MAX + 1)
    for ax, k in zip(axes, k_values):
        savings_curves = all_savings[k]
        q_stars = all_q_stars[k]
        colours = CLUSTER_COLOURS
        for c in range(k):
            ax.plot(Q_values, savings_curves[c], color=colours[c], linewidth=2,
                    label=f"Cluster {c + 1} (Q*={q_stars[c]})")
            ax.axvline(q_stars[c], color=colours[c], linestyle="--", linewidth=1.2, alpha=0.7)
        ax.set_title(f"K = {k}", fontsize=12)
        ax.set_xlabel("Reassessment session Q", fontsize=10)
        ax.set_xticks(Q_values)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for row in range(nrows):
        axes[row * ncols].set_ylabel("E[sessions saved per child]", fontsize=10)
    fig.suptitle("Newsvendor E[Savings](Q)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_2b(
    trajectories: np.ndarray,
) -> None:
    print("\n--- 2b: Optimal Reassessment Policy ---")

    t_stars = compute_t_star(trajectories)

    all_savings: dict = {}
    all_q_stars: dict = {}

    for k in K_VALUES:
        labels = cluster_clients(trajectories, k)
        savings_curves = compute_savings_curves(t_stars, labels, k)
        q_stars = find_q_stars(savings_curves)
        all_savings[k] = savings_curves
        all_q_stars[k] = q_stars
        print_summary_table(t_stars, labels, savings_curves, q_stars, k)
        plot_spaghetti_plots(
            trajectories, labels, k,
            output_path=BASE_OUTPUT_PATH / f"spaghetti_plots_k={k}.png",
        )

    plot_all_savings_curves(all_savings, all_q_stars)

# ============================================================================
# 2D: PLOTS
# ============================================================================

def plot_t_star_distributions(
    t_stars: np.ndarray,
    labels: np.ndarray,
    k: int,
    output_path: Path = BASE_OUTPUT_PATH / "t_star_distributions.png",
) -> None:
    colours = CLUSTER_COLOURS
    bins = np.arange(0.5, T_MAX + 1.5, 1)

    fig, axes = plt.subplots(1, k, figsize=(4 * k, 4), sharey=False, sharex=True)
    if k == 1:
        axes = [axes]

    for c in range(k):
        ax = axes[c]
        mask = labels == c
        cluster_t = t_stars[mask]
        ax.hist(cluster_t, bins=bins, color=colours[c], edgecolor="white", alpha=0.85)
        ax.set_title(f"Cluster {c + 1}  (n={mask.sum()})", fontsize=11)
        ax.set_xlabel("t* (session)", fontsize=9)
        ax.set_xticks(range(1, T_MAX + 1))
        ax.axvline(np.mean(cluster_t), color="black", linestyle="--", linewidth=1.2,
                   label=f"mean={np.mean(cluster_t):.1f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        if c == 0:
            ax.set_ylabel("Count", fontsize=9)

    fig.suptitle("Distribution of t* by Cluster", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_savings_curves(
    savings_curves: np.ndarray,
    q_stars: np.ndarray,
    k: int,
    output_path: Path = BASE_OUTPUT_PATH / "savings_curves.png",
) -> None:
    Q_values = np.arange(1, T_MAX + 1)
    colours = CLUSTER_COLOURS

    fig, ax = plt.subplots(figsize=(8, 5))
    for c in range(k):
        ax.plot(Q_values, savings_curves[c], color=colours[c], linewidth=2,
                label=f"Cluster {c + 1} (Q*={q_stars[c]})")
        ax.axvline(q_stars[c], color=colours[c], linestyle="--", linewidth=1.2, alpha=0.7)

    ax.set_xlabel("Reassessment session Q", fontsize=11)
    ax.set_ylabel("E[sessions saved per child]", fontsize=11)
    ax.set_title("Newsvendor E[Savings](Q) by Cluster", fontsize=13)
    ax.set_xticks(Q_values)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_q_star_vs_mean_t_star(
    t_stars: np.ndarray,
    labels: np.ndarray,
    savings_curves: np.ndarray,
    q_stars: np.ndarray,
    k: int,
    output_path: Path = BASE_OUTPUT_PATH / "grouped_bar_savings.png",
) -> None:
    colours = CLUSTER_COLOURS
    optimised = np.array([savings_curves[c, q_stars[c] - 1] for c in range(k)])
    baseline = np.zeros(k)
    for c in range(k):
        mask = labels == c
        mean_t = int(round(np.mean(t_stars[mask])))
        mean_t = int(np.clip(mean_t, 1, T_MAX))
        baseline[c] = savings_curves[c, mean_t - 1]

    x = np.arange(k)
    width = 0.35
    fig, ax = plt.subplots(figsize=(6 + k, 5))
    bars1 = ax.bar(x - width / 2, optimised, width, label="Optimized Q*",
                   color=colours[:k], edgecolor="white")
    bars2 = ax.bar(x + width / 2, baseline, width, label="Baseline mean(t*)",
                   color=colours[:k], edgecolor="black", alpha=0.5)

    ax.set_xlabel("Cluster", fontsize=11)
    ax.set_ylabel("E[sessions saved per child]", fontsize=11)
    ax.set_title("Optimized vs Baseline Expected Savings per Cluster", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {c + 1}" for c in range(k)], fontsize=10)
    legend_elements = [
        Patch(facecolor='gray', edgecolor='white', label='Optimized Q*'),
        Patch(facecolor='gray', alpha=0.5, edgecolor='white', label='Baseline mean(t*)')
    ]
    ax.legend(handles=legend_elements, fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_2d(
    trajectories: np.ndarray,
    client_ids: List[str],
    k: int,
) -> None:
    print(f"\n--- 2d: Plots ---")

    labels = cluster_clients(trajectories, k)
    t_stars = compute_t_star(trajectories)
    savings_curves = compute_savings_curves(t_stars, labels, k)
    q_stars = find_q_stars(savings_curves)

    plot_t_star_distributions(t_stars, labels, k)
    plot_savings_curves(savings_curves, q_stars, k)
    plot_q_star_vs_mean_t_star(t_stars, labels, savings_curves, q_stars, k)

    total_baseline = 0
    total_optimized = 0
    for c in range(k):
        mask = labels == c
        size = mask.sum()
        mean_t = int(np.clip(round(np.mean(t_stars[mask])), 1, T_MAX))
        total_baseline += savings_curves[c, mean_t - 1] * size
        total_optimized += savings_curves[c, q_stars[c] - 1] * size

    print(f"\nTotal sessions saved (baseline):  {total_baseline:}")
    print(f"Total sessions saved (optimized): {total_optimized}")
    print(f"Delta: {total_optimized - total_baseline} sessions\n")

    df = pd.DataFrame({"client_id": client_ids, "cluster": labels + 1, "t_star": t_stars})
    df.to_csv(BASE_OUTPUT_PATH / "t_star_assignments.csv", index=False)

# ============================================================================
# HELPER
# ============================================================================

def print_summary_table(
    t_stars: np.ndarray,
    labels: np.ndarray,
    savings_curves: np.ndarray,
    q_stars: np.ndarray,
    k: int,
) -> None:
    header = f"{'Cluster':>8}  {'Size':>6}  {'Q*':>6}  {'E[saved/child]':>16}  {'% sessions saved':>18}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    total_size = 0
    total_sessions_saved = 0.0
    total_q = 0
    for c in range(k):
        mask = labels == c
        size = int(mask.sum())
        q_star = int(q_stars[c])
        expected_savings = savings_curves[c, q_star - 1]
        percent_saved = expected_savings / T_MAX * 100
        print(f"  {c + 1:>6}  {size:>6}  {q_star:>6}  {expected_savings:>16.3f}  {percent_saved:>17.1f}%")
        total_size += size
        total_sessions_saved += size * expected_savings
    total_percent = total_sessions_saved / (total_size * T_MAX) * 100 if total_size > 0 else 0.0
    print("-" * len(header))
    print(f"  {'Total':>6}  {'—':>6}  {'—':>6}  {'—':>16}  {total_percent:>17.1f}%")
    print("=" * len(header))

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    trajectories, client_ids = load_data()

    run_2a(trajectories, INITIAL_K)

    run_2b(trajectories)

    run_2d(trajectories, client_ids, FINAL_K)
