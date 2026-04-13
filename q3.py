from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ============================================================================
# CONSTANTS
# ============================================================================

FINAL_K = 3
T_MAX = 12

CLUSTER_COLOURS = ["tab:blue", "tab:red", "tab:green"]

BASE_OUTPUT_PATH = Path("output/q3")

# ============================================================================
# DATA LOADING
# ============================================================================

BASE_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

def load_data() -> pd.DataFrame:
    features = pd.read_csv("data/client_features.csv")
    features["client_id"] = features["client_id"].astype(str).str.strip()

    assignments = pd.read_csv("output/q2/t_star_assignments.csv")
    assignments["client_id"] = assignments["client_id"].astype(str).str.strip()

    df = features.merge(assignments[["client_id", "cluster", "t_star"]], on="client_id", how="inner")
    return df

# ============================================================================
# 3a: EDA — INTAKE FEATURES BY TRAJECTORY TYPE
# ============================================================================

def run_3a(df: pd.DataFrame) -> None:
    print("\n--- 3a: Exploring Intake Features by Trajectory Type ---")

    clusters = sorted(df["cluster"].unique())  # [1, 2, 3]
    colours = CLUSTER_COLOURS
    x = np.arange(len(clusters))
    xtick_labels = [f"Cluster {c}" for c in clusters]

    # ----------------------------------------------------------------
    # Plot 1: Box plots for continuous features (age & complexity)
    # ----------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, feature, ylabel, title in [
        (ax1, "age_years",        "Age (years)",       "Age at Intake by Cluster"),
        (ax2, "complexity_score", "Complexity Score",  "Complexity Score at Intake by Cluster"),
    ]:
        data = [df[df["cluster"] == c][feature].values for c in clusters]
        bp = ax.boxplot(data, positions=clusters, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2))
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(colours[i])
            patch.set_alpha(0.7)
        ax.set_xticks(clusters)
        ax.set_xticklabels(xtick_labels)
        ax.set_xlabel("Cluster", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

    fig1.suptitle("Continuous Intake Features by Trajectory Cluster", fontsize=13)
    fig1.tight_layout()
    fig1.savefig(BASE_OUTPUT_PATH / "eda_continuous_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # ----------------------------------------------------------------
    # Plot 2: Grouped bar charts for categorical features
    # ----------------------------------------------------------------
    reasons = sorted(df["referral_reason"].unique())
    reason_props = pd.crosstab(df["cluster"], df["referral_reason"], normalize="index")
    reason_props = reason_props.reindex(columns=reasons, fill_value=0)

    genders = sorted(df["gender"].unique())
    gender_props = pd.crosstab(df["cluster"], df["gender"], normalize="index")
    gender_props = gender_props.reindex(columns=genders, fill_value=0)

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 5))

    n_reasons = len(reasons)
    width = 0.7 / n_reasons
    reason_colours = ["tab:green", "tab:orange", "tab:purple", "tab:pink"]
    for j, reason in enumerate(reasons):
        offset = (j - n_reasons / 2 + 0.5) * width
        ax3.bar(x + offset, reason_props[reason].values, width,
                label=reason, color=reason_colours[j], edgecolor="white")
    ax3.set_xticks(x)
    ax3.set_xticklabels(xtick_labels)
    ax3.set_xlabel("Cluster", fontsize=10)
    ax3.set_ylabel("Proportion", fontsize=10)
    ax3.set_title("Referral Reason by Cluster", fontsize=11)
    ax3.legend(title="Referral Reason", fontsize=9)
    ax3.grid(True, alpha=0.3, axis="y")

    g_colours = ["tab:pink", "tab:cyan"]
    bar_width = 0.35
    for j, g in enumerate(genders):
        offset = (j - len(genders) / 2 + 0.5) * bar_width
        ax4.bar(x + offset, gender_props[g].values, bar_width,
                label=g, color=g_colours[j], edgecolor="white")
    ax4.set_xticks(x)
    ax4.set_xticklabels(xtick_labels)
    ax4.set_xlabel("Cluster", fontsize=10)
    ax4.set_ylabel("Proportion", fontsize=10)
    ax4.set_title("Gender by Cluster", fontsize=11)
    ax4.legend(title="Gender", fontsize=9)
    ax4.grid(True, alpha=0.3, axis="y")

    fig2.suptitle("Categorical Intake Features by Trajectory Cluster", fontsize=13)
    fig2.tight_layout()
    fig2.savefig(BASE_OUTPUT_PATH / "eda_categorical_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # ----------------------------------------------------------------
    # Console Summary
    # ----------------------------------------------------------------
    print(f"\n{"=" * 62}")
    print(f"  {'CONTINUOUS FEATURES BY CLUSTER':^56}")
    print("=" * 62)
    cont = (
        df.groupby("cluster")[["age_years", "complexity_score"]]
        .agg(["mean", "std", "min", "max"])
    )
    cont.columns = [f"{feat} {stat}" for feat, stat in cont.columns]
    cont.index = [f"Cluster {c}" for c in cont.index]

    age_cols = [c for c in cont.columns if c.startswith("age_years")]
    cplx_cols = [c for c in cont.columns if c.startswith("complexity")]

    print(f"\n  {'Age at Intake'}")
    print(f"  {'':18}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*58}")
    for idx in cont.index:
        vals = cont.loc[idx, age_cols]
        print(f"  {idx:18}  {vals.iloc[0]:8.3f}  {vals.iloc[1]:8.3f}  {vals.iloc[2]:8.3f}  {vals.iloc[3]:8.3f}")

    print(f"\n  {'Complexity Score'}")
    print(f"  {'':18}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*58}")
    for idx in cont.index:
        vals = cont.loc[idx, cplx_cols]
        print(f"  {idx:18}  {vals.iloc[0]:8.3f}  {vals.iloc[1]:8.3f}  {vals.iloc[2]:8.3f}  {vals.iloc[3]:8.3f}")

    rr = reason_props.copy()
    rr.index = [f"Cluster {c}" for c in rr.index]
    col_w = 14
    rr_table_w = 2 + 18 + (col_w + 2) * len(rr.columns) + 2
    print(f"\n{'=' * rr_table_w}")
    print(f"  {'REFERRAL REASON PROPORTIONS BY CLUSTER':^{rr_table_w - 4}}")
    print(f"{'=' * rr_table_w}")
    header = f"  {'':18}" + "".join(f"  {col:>{col_w}}" for col in rr.columns)
    print(f"\n{header}")
    print(f"  {'-'*(18 + (col_w + 2) * len(rr.columns))}")
    for idx, row in rr.iterrows():
        line = f"  {idx:18}" + "".join(f"  {v:>{col_w}.1%}" for v in row)
        print(line)

    gp = gender_props.copy()
    gp.index = [f"Cluster {c}" for c in gp.index]
    col_w = 10
    gp_table_w = 2 + 18 + (col_w + 2) * len(gp.columns) + 2
    print(f"\n{'=' * gp_table_w}")
    print(f"  {'GENDER PROPORTIONS BY CLUSTER':^{gp_table_w - 4}}")
    print(f"{'=' * gp_table_w}")
    header = f"  {'':18}" + "".join(f"  {col:>{col_w}}" for col in gp.columns)
    print(f"\n{header}")
    print(f"  {'-'*(18 + (col_w + 2) * len(gp.columns))}")
    for idx, row in gp.iterrows():
        line = f"  {idx:18}" + "".join(f"  {v:>{col_w}.1%}" for v in row)
        print(line)
    print(f"\n")


# ============================================================================
# 3b: CLASSIFICATION — PREDICT TRAJECTORY GROUP
# ============================================================================

FEATURE_COLS = ["age_years", "complexity_score", "gender", "referral_reason"]

def run_3b(df: pd.DataFrame) -> None:
    print("\n--- 3b: Training Classifiers for Trajectory Group Prediction ---")

    X = df[FEATURE_COLS]
    y = df["cluster"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", ["age_years", "complexity_score"]),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), ["gender", "referral_reason"]),
        ]
    )

    models = {
        "Logistic Regression": Pipeline([
            ("pre", preprocessor),
            ("clf", LogisticRegression(multi_class="multinomial", max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("pre", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
    }

    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
        report = classification_report(y_test, y_pred, labels=[1, 2, 3],
                                        target_names=["Cluster 1", "Cluster 2", "Cluster 3"])
        results[name] = {"pipeline": pipeline, "acc": acc, "cm": cm, "report": report, "pred": y_pred}

        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cluster 1", "Cluster 2", "Cluster 3"])
        disp.plot(ax=ax, colorbar=True, cmap="Blues")
        ax.set_title(f"Confusion Matrix — {name}", fontsize=12)
        fig.tight_layout()
        fname = "confusion_matrix_logreg.png" if "Logistic" in name else "confusion_matrix_rf.png"
        fig.savefig(BASE_OUTPUT_PATH / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ----------------------------------------------------------------
    # Console Summary
    # ----------------------------------------------------------------
    sep = "=" * 62

    print(f"\n{'=' * 62}")
    print(f"  {'MODEL ACCURACY COMPARISON':^58}")
    print(f"{'=' * 62}")
    print(f"\n  {'Model':<28}  {'Train N':>8}  {'Test N':>7}  {'Accuracy':>9}")
    print(f"  {'-'*58}")
    for name, res in results.items():
        print(f"  {name:<28}  {len(X_train):>8}  {len(X_test):>7}  {res['acc']:>8.1%}")

    classes = ["Cluster 1", "Cluster 2", "Cluster 3"]
    col_w = 11
    row_w = 18
    tbl_w = 2 + row_w + (col_w + 2) * 4 + 2

    for name, res in results.items():
        report_dict = classification_report(
            y_test, res["pred"], labels=[1, 2, 3],
            target_names=classes, output_dict=True
        )
        print(f"\n{'=' * tbl_w}")
        title = f"CLASSIFICATION REPORT — {name.upper()}"
        print(f"  {title:^{tbl_w - 4}}")
        print(f"{'=' * tbl_w}")
        header = f"  {'':>{row_w}}" + "".join(f"  {'Precision':>{col_w}}"
                                               f"  {'Recall':>{col_w}}"
                                               f"  {'F1-Score':>{col_w}}"
                                               f"  {'Support':>{col_w}}")
        print(f"\n  {'':>{row_w}}  {'Precision':>{col_w}}  {'Recall':>{col_w}}  {'F1-Score':>{col_w}}  {'Support':>{col_w}}")
        print(f"  {'-'*(row_w + (col_w + 2) * 4)}")
        for cls in classes:
            d = report_dict[cls]
            print(f"  {cls:>{row_w}}  {d['precision']:>{col_w}.3f}  {d['recall']:>{col_w}.3f}  {d['f1-score']:>{col_w}.3f}  {int(d['support']):>{col_w}}")
        print(f"  {'-'*(row_w + (col_w + 2) * 4)}")
        d = report_dict["weighted avg"]
        print(f"  {'Weighted Avg':>{row_w}}  {d['precision']:>{col_w}.3f}  {d['recall']:>{col_w}.3f}  {d['f1-score']:>{col_w}.3f}  {int(d['support']):>{col_w}}")
    print()

    return results["Logistic Regression"]["pipeline"]


# ============================================================================
# 3c: WAITLIST CAPACITY ESTIMATION
# ============================================================================

def run_3c(pipeline: Pipeline) -> None:
    print("\n--- 3c: Waitlist Capacity Estimation ---")

    waitlist = pd.read_csv("data/waitlist.csv")
    waitlist["client_id"] = waitlist["client_id"].astype(str).str.strip()
    waitlist["predicted_cluster"] = pipeline.predict(waitlist[FEATURE_COLS])

    assignments = pd.read_csv("output/q2/t_star_assignments.csv")
    clusters = sorted(assignments["cluster"].unique())

    q_stars: dict[int, int] = {}
    f_at_q_star: dict[int, float] = {}
    for c in clusters:
        t_stars_c = assignments[assignments["cluster"] == c]["t_star"].values
        best_q, best_savings, best_f = 1, -1.0, 0.0
        for Q in range(1, T_MAX + 1):
            F = float(np.mean(t_stars_c <= Q))
            s = F * (T_MAX - Q)
            if s > best_savings:
                best_savings, best_q, best_f = s, Q, F
        q_stars[c] = best_q
        f_at_q_star[c] = best_f

    # E[delivered | Q*_c] = F_c * Q*_c + (1 - F_c) * T_MAX
    e_delivered: dict[int, float] = {
        c: f_at_q_star[c] * q_stars[c] + (1 - f_at_q_star[c]) * T_MAX
        for c in clusters
    }

    waitlist["q_star"] = waitlist["predicted_cluster"].map(q_stars)
    waitlist["e_delivered"] = waitlist["predicted_cluster"].map(e_delivered)

    # ----------------------------------------------------------------
    # Console summary
    # ----------------------------------------------------------------
    n_waitlist = len(waitlist)
    baseline_total = n_waitlist * T_MAX  # 35 * 12 = 420

    col_w = 14
    row_w = 11
    tbl_w = 2 + row_w + (col_w + 2) * 5 + 2
    print(f"\n{'=' * tbl_w}")
    print(f"  {'WAITLIST CAPACITY BREAKDOWN BY CLUSTER':^{tbl_w - 4}}")
    print(f"{'=' * tbl_w}")
    print(f"\n  {'':>{row_w}}  {'N predicted':>{col_w}}  {'Q*':>{col_w}}  {'F(Q*)':>{col_w}}  {'E[sessions]':>{col_w}}  {'Total sessions':>{col_w}}")
    print(f"  {'-'*(row_w + (col_w + 2) * 5)}")

    grand_total = 0.0
    for c in clusters:
        mask = waitlist["predicted_cluster"] == c
        n_c = int(mask.sum())
        q = q_stars[c]
        f = f_at_q_star[c]
        e = e_delivered[c]
        total_c = n_c * e
        grand_total += total_c
        print(f"  {f'Cluster {c}':>{row_w}}  {n_c:>{col_w}}  {q:>{col_w}}  {f:>{col_w}.3f}  {e:>{col_w}.2f}  {total_c:>{col_w}.1f}")

    print(f"  {'-'*(row_w + (col_w + 2) * 5)}")
    print(f"  {'Total':>{row_w}}  {n_waitlist:>{col_w}}  {'—':>{col_w}}  {'—':>{col_w}}  {'—':>{col_w}}  {grand_total:>{col_w}.1f}")

    sessions_saved = baseline_total - grand_total
    percent_saved = sessions_saved / baseline_total * 100
    print(f"\n{'=' * 54}")
    print(f"  {'SUMMARY':^50}")
    print(f"{'=' * 54}")
    print(f"\n  {'Metric':<36}  {'Value':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Baseline (35 clients × 12 sessions)':<36}  {baseline_total:>12}")
    print(f"  {'Q* policy':<36}  {round(grand_total):>12}")
    print(f"  {'Sessions saved':<36}  {round(sessions_saved):>12}")
    print(f"  {'% capacity saved':<36}  {percent_saved:>11.1f}%")
    print()

    out = waitlist[["client_id", "predicted_cluster", "q_star", "e_delivered"]]
    out.to_csv(BASE_OUTPUT_PATH / "waitlist_predictions.csv", index=False)

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    df = load_data()

    run_3a(df)

    # run_3b(df)
    logreg_pipeline = run_3b(df)

    run_3c(logreg_pipeline)
