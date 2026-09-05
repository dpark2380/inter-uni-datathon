"""Visualisation generator for the Inter-Uni Datathon.

Generates publication-quality charts saved to .output/figures/:
1. calibration_curve.png: Reliability diagrams comparing probability calibration across all models.
2. roc_pr_curves.png: ROC and Precision-Recall overlays.
3. delinquency_cascade.png: Default rate progression by repayment status.
4. credit_utilization_headroom.png: Utilization inflection curve.
5. financial_cost_curve.png: Asymmetric loan write-off vs. customer friction cost curve.
6. demographic_fairness_audit.png: Subgroup fairness analysis across demographics.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import DATA_DIR, ID, OUT, TARGET, clean, load_predictions

FIGURES_DIR = OUT / "figures"
sns.set_theme(style="whitegrid", palette="muted")


def setup_figures_dir():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_calibration_curves(y_true, model_preds):
    """Plot reliability diagram (calibration curve) for all trained models."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

    # Perfect calibration diagonal
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (y=x)", alpha=0.7)

    colors = sns.color_palette("tab10", len(model_preds))

    for (name, prob), color in zip(model_preds.items(), colors):
        prob_true, prob_pred = calibration_curve(y_true, prob, n_bins=10, strategy="uniform")
        ax1.plot(prob_pred, prob_true, marker="o", linewidth=2, label=name, color=color)
        ax2.hist(prob, range=(0, 1), bins=30, histtype="step", lw=1.5, label=name, color=color)

    ax1.set_ylabel("Empirical Default Probability (Observed)", fontsize=11, fontweight="bold")
    ax1.set_title("Reliability Diagram: Model Probability Calibration (Binary Log Loss)", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)
    ax1.set_ylim(-0.02, 1.02)

    ax2.set_xlabel("Predicted Default Probability", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=11, fontweight="bold")
    ax2.set_title("Probability Distribution Density", fontsize=10)

    plt.tight_layout()
    out_path = FIGURES_DIR / "calibration_curve.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_roc_pr_curves(y_true, model_preds):
    """Plot overlay of ROC and Precision-Recall curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = sns.color_palette("tab10", len(model_preds))

    for (name, prob), color in zip(model_preds.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)

        from sklearn.metrics import auc
        roc_auc = auc(fpr, tpr)
        pr_auc = auc(recall, precision)

        ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.4f})", color=color)
        ax2.plot(recall, precision, lw=2, label=f"{name} (PR-AUC = {pr_auc:.4f})", color=color)

    # Baselines
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    base_rate = np.mean(y_true)
    ax2.axhline(base_rate, color="k", linestyle="--", alpha=0.5, label=f"Base Rate ({base_rate:.2f})")

    ax1.set_title("Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", fontsize=11)
    ax1.set_ylabel("True Positive Rate", fontsize=11)
    ax1.legend(loc="lower right")

    ax2.set_title("Precision-Recall (PR) Curve", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall", fontsize=11)
    ax2.set_ylabel("Precision", fontsize=11)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    out_path = FIGURES_DIR / "roc_pr_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_delinquency_cascade(df):
    """Plot the non-linear risk escalation as months of payment delinquency increase."""
    fig, ax = plt.subplots(figsize=(9, 5))

    # Group by PAY_0
    pay_summary = df.groupby("PAY_0")["default"].agg(["mean", "count"]).reset_index()
    # Filter common payment codes
    pay_summary = pay_summary[pay_summary["count"] > 50]

    bars = ax.bar(
        pay_summary["PAY_0"].astype(str),
        pay_summary["mean"] * 100,
        color=sns.color_palette("Reds_r", len(pay_summary)),
        edgecolor="black",
        linewidth=0.8,
    )

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("The Delinquency Cascade: Default Rate by Most Recent Payment Status (PAY_0)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Repayment Status Code (-2: No Use, -1: Paid in Full, 0: Revolving, 1+: Months Late)", fontsize=11)
    ax.set_ylabel("Empirical Default Rate (%)", fontsize=11)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    out_path = FIGURES_DIR / "delinquency_cascade.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_credit_utilization_headroom(df):
    """Plot credit utilization vs default probability."""
    fig, ax = plt.subplots(figsize=(9, 5))

    df_plot = df.copy()
    df_plot["util"] = (df_plot["BILL_AMT1"] / df_plot["LIMIT_BAL"]).clip(-0.2, 1.5)
    df_plot["util_bin"] = pd.cut(df_plot["util"], bins=np.linspace(-0.2, 1.5, 18))

    util_rates = df_plot.groupby("util_bin", observed=True)["default"].mean() * 100
    bin_centers = [b.mid for b in util_rates.index]

    ax.plot(bin_centers, util_rates.values, marker="s", color="#d95f02", lw=2.5, markersize=7)
    ax.axvline(1.0, color="red", linestyle="--", lw=1.5, label="Credit Limit Capacity (100%)")

    ax.set_title("Credit Utilization Inflection: Debt Exposure vs Default Probability", fontsize=12, fontweight="bold")
    ax.set_xlabel("Credit Utilization Ratio (BILL_AMT1 / LIMIT_BAL)", fontsize=11)
    ax.set_ylabel("Empirical Default Rate (%)", fontsize=11)
    ax.legend(loc="upper left")

    plt.tight_layout()
    out_path = FIGURES_DIR / "credit_utilization_headroom.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_financial_cost_curve(y_true, prob_pred, cost_fn=5000, cost_fp=200):
    """Plot asymmetric financial cost curve across classification decision thresholds."""
    fig, ax = plt.subplots(figsize=(9, 5))

    thresholds = np.linspace(0.01, 0.99, 100)
    total_costs = []

    for t in thresholds:
        preds = (prob_pred >= t).astype(int)
        fn = np.sum((y_true == 1) & (preds == 0))
        fp = np.sum((y_true == 0) & (preds == 1))
        cost = fn * cost_fn + fp * cost_fp
        total_costs.append(cost / 1e6)  # Millions

    optimal_idx = np.argmin(total_costs)
    opt_t = thresholds[optimal_idx]
    min_cost = total_costs[optimal_idx]

    ax.plot(thresholds, total_costs, color="#1b9e77", lw=2.5, label="Expected Financial Loss ($M)")
    ax.scatter([opt_t], [min_cost], color="red", s=100, zorder=5, label=f"Optimal Threshold (τ = {opt_t:.2f}, ${min_cost:.2f}M)")
    ax.axvline(0.5, color="black", linestyle=":", label="Naive Default Threshold (τ = 0.50)")

    ax.set_title(f"Financial Decision Curve: Expected Loan Loss (FN Cost: ${cost_fn:,}, FP Cost: ${cost_fp:,})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold (Probability of Default)", fontsize=11)
    ax.set_ylabel("Total Financial Loss ($ Millions)", fontsize=11)
    ax.legend(loc="upper right")

    plt.tight_layout()
    out_path = FIGURES_DIR / "financial_cost_curve.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_demographic_fairness(df, best_pred):
    """Plot default rate parity across demographic subgroups."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    df_eval = df.copy()
    df_eval["pred"] = best_pred

    # 1. Sex
    sex_labels = {1: "Male", 2: "Female"}
    sex_grp = df_eval.groupby("SEX")[["default", "pred"]].mean() * 100
    sex_grp.index = sex_grp.index.map(sex_labels)
    sex_grp.plot(kind="bar", ax=axes[0], color=["#7570b3", "#e7298a"], rot=0)
    axes[0].set_title("Demographic Parity: Sex", fontweight="bold")
    axes[0].set_ylabel("Rate (%)")
    axes[0].legend(["Observed Default", "Model Predicted"])

    # 2. Education
    edu_labels = {1: "Grad School", 2: "University", 3: "High School", 4: "Other"}
    edu_grp = df_eval.groupby("EDUCATION")[["default", "pred"]].mean() * 100
    edu_grp.index = edu_grp.index.map(lambda x: edu_labels.get(x, "Other"))
    edu_grp.plot(kind="bar", ax=axes[1], color=["#7570b3", "#e7298a"], rot=15)
    axes[1].set_title("Demographic Parity: Education", fontweight="bold")
    axes[1].legend(["Observed Default", "Model Predicted"])

    # 3. Marriage
    mar_labels = {1: "Married", 2: "Single", 3: "Other"}
    mar_grp = df_eval.groupby("MARRIAGE")[["default", "pred"]].mean() * 100
    mar_grp.index = mar_grp.index.map(lambda x: mar_labels.get(x, "Other"))
    mar_grp.plot(kind="bar", ax=axes[2], color=["#7570b3", "#e7298a"], rot=0)
    axes[2].set_title("Demographic Parity: Marital Status", fontweight="bold")
    axes[2].legend(["Observed Default", "Model Predicted"])

    plt.tight_layout()
    out_path = FIGURES_DIR / "demographic_fairness_audit.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_f1_threshold_curve(y_true, prob_pred, model_name="Ensemble Blend"):
    """Plot Precision, Recall, and F1-score across decision thresholds."""
    fig, ax = plt.subplots(figsize=(9, 5))

    thresholds = np.linspace(0.05, 0.95, 181)
    f1_scores = []
    precisions = []
    recalls = []

    for t in thresholds:
        preds = (prob_pred >= t).astype(int)
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f1)

    best_idx = np.argmax(f1_scores)
    best_t = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    best_p = precisions[best_idx]
    best_r = recalls[best_idx]

    # Metrics at default tau = 0.50
    default_idx = (np.abs(thresholds - 0.50)).argmin()
    default_f1 = f1_scores[default_idx]
    default_p = precisions[default_idx]
    default_r = recalls[default_idx]

    ax.plot(thresholds, f1_scores, color="#e41a1c", lw=2.5, label=f"F1-Score (Max: {best_f1:.4f} at τ = {best_t:.2f})")
    ax.plot(thresholds, precisions, color="#377eb8", lw=2, linestyle="--", label=f"Precision (at τ*: {best_p:.4f})")
    ax.plot(thresholds, recalls, color="#4daf4a", lw=2, linestyle="-.", label=f"Recall (at τ*: {best_r:.4f})")

    # Mark optimal threshold
    ax.axvline(best_t, color="#e41a1c", linestyle=":", lw=1.5, alpha=0.8)
    ax.scatter([best_t], [best_f1], color="#e41a1c", s=100, zorder=5)

    # Mark default 0.5 threshold
    ax.axvline(0.50, color="gray", linestyle=":", lw=1.5, alpha=0.8, label=f"Default Threshold τ = 0.50 (F1: {default_f1:.4f}, Recall: {default_r:.4f})")
    ax.scatter([0.50], [default_f1], color="gray", s=80, zorder=5)

    ax.set_title(f"F1-Score & Trade-offs vs Decision Threshold ({model_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold (τ)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0.05, 0.95)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    out_path = FIGURES_DIR / "f1_threshold_curve.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_confusion_matrices(y_true, prob_pred, model_name="Ensemble Blend"):
    """Plot side-by-side confusion matrices: default threshold (0.50) vs F1-optimal threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    thresholds = np.linspace(0.10, 0.90, 81)
    f1s = [f1_score(y_true, (prob_pred >= t).astype(int), zero_division=0) for t in thresholds]
    best_t = thresholds[np.argmax(f1s)]

    for ax, t, title in zip(
        axes,
        [0.50, best_t],
        [f"Default Threshold (τ = 0.50)", f"F1-Optimal Threshold (τ = {best_t:.2f})"],
    ):
        preds = (prob_pred >= t).astype(int)
        cm = confusion_matrix(y_true, preds)
        total = np.sum(cm)

        acc = (cm[0, 0] + cm[1, 1]) / total
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)

        labels = [
            [f"True Negative (TN)\n{cm[0,0]:,}\n({cm[0,0]/total*100:.1f}%)", f"False Positive (FP)\n{cm[0,1]:,}\n({cm[0,1]/total*100:.1f}%)"],
            [f"False Negative (FN)\n{cm[1,0]:,}\n({cm[1,0]/total*100:.1f}%)", f"True Positive (TP)\n{cm[1,1]:,}\n({cm[1,1]/total*100:.1f}%)"],
        ]

        sns.heatmap(
            cm,
            annot=np.array(labels),
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"fontsize": 10, "fontweight": "bold"},
            linewidths=1,
            linecolor="gray",
        )
        ax.set_title(f"{title}\nAcc: {acc:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | F1: {f1:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontsize=11)
        ax.set_ylabel("Actual Class", fontsize=11)
        ax.set_xticklabels(["0 (Repay)", "1 (Default)"])
        ax.set_yticklabels(["0 (Repay)", "1 (Default)"])

    plt.suptitle(f"Confusion Matrix Comparison: Default vs Tuned Operating Point ({model_name})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def generate_all():
    setup_figures_dir()
    train_file = DATA_DIR / "train_clean.csv" if (DATA_DIR / "train_clean.csv").exists() else DATA_DIR / "train.csv"
    train = clean(pd.read_csv(train_file, dtype={ID: str}))
    y_true = train[TARGET].to_numpy()

    # Load all available model predictions
    candidates = ["baseline", "nn", "rf", "lgbm", "blend", "stack", "catboost", "xgboost"]
    model_preds = {}
    for m in candidates:
        oof_path = OUT / f"oof_{m}.npy"
        if oof_path.exists():
            model_preds[m.upper()] = np.load(oof_path)

    if not model_preds:
        print("No predictions found in .output/. Run models first!")
        return

    print(f"Generating full visualization suite for models: {list(model_preds.keys())}...")
    plot_calibration_curves(y_true, model_preds)
    plot_roc_pr_curves(y_true, model_preds)
    plot_delinquency_cascade(train)
    plot_credit_utilization_headroom(train)

    best_model_name = "BLEND" if "BLEND" in model_preds else list(model_preds.keys())[0]
    best_pred = model_preds[best_model_name]
    plot_financial_cost_curve(y_true, best_pred)
    plot_demographic_fairness(train, best_pred)
    plot_f1_threshold_curve(y_true, best_pred, model_name=best_model_name)
    plot_confusion_matrices(y_true, best_pred, model_name=best_model_name)

    print(f"\nAll publication figures successfully saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    generate_all()
