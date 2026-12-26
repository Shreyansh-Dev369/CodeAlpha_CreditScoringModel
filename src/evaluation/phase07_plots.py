"""Publication-grade Phase 07 calibration, threshold, and final test-evaluation charts."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any

_TMP_MPL = Path(__file__).resolve().parents[2] / ".tmp" / "mpl"
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_MPL))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.config import DATASET_DOI, DATASET_LICENSE  # noqa: E402

COLOR_PRIMARY = "#1F5A8A"
COLOR_ACCENT = "#C0392B"
COLOR_TEAL = "#2A7B76"
COLOR_AMBER = "#9A6700"
COLOR_SLATE = "#4A5568"
SAVE_DPI = 180
SOURCE = (
    f"UCI Default of Credit Card Clients (ID: 350, Taiwan 2005) | "
    f"DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)


def _finish(fig: plt.Figure, out_path: Path, caption: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(78, int(fig.get_figwidth() * 14.2))
    wrapped = textwrap.fill(caption, width=max_chars)
    bottom_pad = 0.045 if wrapped.count("\n") == 0 else 0.072
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.015, bottom_pad, 0.99, 0.955))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def plot_calibration_comparison_validation(
    comp_df: pd.DataFrame,
    val_probs: dict[str, np.ndarray[Any, Any]],
    curves: dict[str, dict[str, list[float]]],
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1))
    ax1.plot([0, 1], [0, 1], "--", color=COLOR_SLATE, linewidth=1.2, label="Perfect calibration")

    style_map = {
        "none_raw": ("Raw (uncalibrated)", COLOR_PRIMARY),
        "sigmoid": ("Sigmoid / Platt (5-fold CV)", COLOR_ACCENT),
        "isotonic": ("Isotonic (5-fold CV)", COLOR_TEAL),
    }
    for _, row in comp_df.iterrows():
        key = str(row["calibration_method"])
        label, color = style_map.get(key, (key, COLOR_AMBER))
        c = curves[key]
        ax1.plot(
            c["mean_pred"],
            c["frac_pos"],
            marker="o",
            linewidth=1.9,
            color=color,
            label=f"{label}\n(Brier={row['brier_score']:.4f}, ECE={row['ece_10_quantile']:.4f})",
        )
        sns.kdeplot(val_probs[key], ax=ax2, color=color, linewidth=1.7, clip=(0, 1), label=label)

    ax1.set_title("Validation Reliability Curve (10 Quantile Bins)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Default Fraction")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    ax2.set_title("Validation Probability Distributions", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Probability P(default = 1)")
    ax2.set_ylabel("Density")
    ax2.set_xlim(0, 1)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Probability Calibration Comparison on Validation (Train-CV Fitted)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    return _finish(fig, out_path, f"Validation set only (n=4,500); test untouched | {SOURCE}")


def plot_threshold_optimization_validation(
    sweep_df: pd.DataFrame,
    selected_threshold: float,
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

    for col, label, color in (
        ("precision", "Precision (Class 1)", COLOR_PRIMARY),
        ("recall", "Recall (Class 1)", COLOR_ACCENT),
        ("f1", "F1-Score (Primary Objective)", COLOR_TEAL),
        ("f2", "F2-Score (Recall-weighted)", COLOR_AMBER),
        ("balanced_accuracy", "Balanced Accuracy", COLOR_SLATE),
    ):
        ax1.plot(sweep_df["threshold"], sweep_df[col], linewidth=1.9, color=color, label=label)

    ax1.axvline(0.50, color="#718096", linestyle=":", linewidth=1.4, label="Reference t = 0.50")
    ax1.axvline(
        selected_threshold,
        color="#1A202C",
        linestyle="--",
        linewidth=1.5,
        label=f"Selected t* = {selected_threshold:.2f} (max F1)",
    )
    ax1.set_title("Threshold Trade-Offs (Validation Set Only)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Classification Threshold")
    ax1.set_ylabel("Metric Score")
    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(0, 1.02)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        fontsize=7.6,
        frameon=False,
        ncol=2,
    )
    sns.despine(ax=ax1)

    ax2.plot(
        sweep_df["threshold"],
        sweep_df["fp"],
        linewidth=2.0,
        color=COLOR_PRIMARY,
        label="False Positives (FP)",
    )
    ax2.plot(
        sweep_df["threshold"],
        sweep_df["fn"],
        linewidth=2.0,
        color=COLOR_ACCENT,
        label="False Negatives (FN)",
    )
    ax2.axvline(0.50, color="#718096", linestyle=":", linewidth=1.4, label="Reference t = 0.50")
    ax2.axvline(
        selected_threshold,
        color="#1A202C",
        linestyle="--",
        linewidth=1.5,
        label=f"Selected t* = {selected_threshold:.2f}",
    )
    ax2.set_title("Error Counts vs. Threshold (n_val = 4,500)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Classification Threshold")
    ax2.set_ylabel("Number of Validation Accounts")
    ax2.set_xlim(0.05, 0.95)
    ax2.legend(loc="center right", fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Decision Threshold Optimization & Error Trade-Offs (Validation Only)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    return _finish(
        fig,
        out_path,
        f"Selected t*={selected_threshold:.2f} maximizes validation F1 "
        f"(no business cost matrix assumed) | {SOURCE}",
    )


def plot_final_test_evaluation_figures(
    y_test: np.ndarray[Any, Any],
    test_prob: np.ndarray[Any, Any],
    test_metrics_star: dict[str, Any],
    test_metrics_050: dict[str, Any],
    bootstrap_cis: dict[str, dict[str, float]],
    comparison_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate final confusion matrix, ROC, PR, calibration, and CV-vs-Val-vs-Test charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    t_star = float(test_metrics_star["threshold"])
    saved: list[Path] = []

    # 1. Final Confusion Matrix
    cm = np.array(
        [
            [int(test_metrics_star["tn"]), int(test_metrics_star["fp"])],
            [int(test_metrics_star["fn"]), int(test_metrics_star["tp"])],
        ]
    )
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0
    labels = np.array(
        [
            [
                f"TN = {cm[0, 0]:,}\n({cm_pct[0, 0]:.1f}% of Class 0)",
                f"FP = {cm[0, 1]:,}\n({cm_pct[0, 1]:.1f}% of Class 0)",
            ],
            [
                f"FN = {cm[1, 0]:,}\n({cm_pct[1, 0]:.1f}% of Class 1)",
                f"TP = {cm[1, 1]:,}\n({cm_pct[1, 1]:.1f}% of Class 1)",
            ],
        ]
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sns.heatmap(
        cm_pct,
        annot=labels,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Row Percentage (%)"},
        xticklabels=["Predicted 0\n(No Default)", "Predicted 1\n(Default)"],
        yticklabels=["Actual 0\n(No Default)", "Actual 1\n(Default)"],
        ax=ax,
    )
    ax.set_title(
        f"Final Test Confusion Matrix (Frozen t* = {t_star:.2f}, n = {len(y_test):,})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    cm_caption = (
        f"Single untouched test evaluation | F1={test_metrics_star['f1']:.4f}, "
        f"Recall={test_metrics_star['recall']:.4f}, "
        f"Precision={test_metrics_star['precision']:.4f} | {SOURCE}"
    )
    saved.append(
        _finish(
            fig,
            figures_dir / "final_test_confusion_matrix.png",
            cm_caption,
        )
    )

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    auc_ci = bootstrap_cis["roc_auc"]
    roc_label = (
        f"Final Model (ROC-AUC = {test_metrics_star['roc_auc']:.4f}, "
        f"95% CI [{auc_ci['ci_low']:.4f}, {auc_ci['ci_high']:.4f}])"
    )
    star_fpr = 1.0 - float(test_metrics_star["specificity"])
    ref_fpr = 1.0 - float(test_metrics_050["specificity"])
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.plot(
        fpr,
        tpr,
        color=COLOR_PRIMARY,
        linewidth=2.2,
        label=roc_label,
    )
    ax.plot(
        [0, 1], [0, 1], "--", color=COLOR_SLATE, linewidth=1.2, label="Random classifier (0.5000)"
    )
    ax.scatter(
        [star_fpr],
        [float(test_metrics_star["recall"])],
        s=95,
        color=COLOR_ACCENT,
        zorder=5,
        label=(
            f"Frozen t* = {t_star:.2f} "
            f"(TPR={test_metrics_star['recall']:.3f}, FPR={star_fpr:.3f})"
        ),
    )
    ax.scatter(
        [ref_fpr],
        [float(test_metrics_050["recall"])],
        s=75,
        marker="s",
        color=COLOR_AMBER,
        zorder=5,
        label=(
            f"Reference t = 0.50 "
            f"(TPR={test_metrics_050['recall']:.3f}, FPR={ref_fpr:.3f})"
        ),
    )
    ax.set_title("Final Untouched Test ROC Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=ax)
    boot_caption = (
        f"Untouched test set (n={len(y_test):,}); "
        f"2,000-resample stratified bootstrap CI | {SOURCE}"
    )
    saved.append(
        _finish(
            fig,
            figures_dir / "final_test_roc_curve.png",
            boot_caption,
        )
    )

    # 3. PR Curve
    prec_c, rec_c, _ = precision_recall_curve(y_test, test_prob)
    pr_ci = bootstrap_cis["pr_auc"]
    base_rate = float(np.mean(y_test))
    pr_label = (
        f"Final Model (PR-AUC = {test_metrics_star['pr_auc']:.4f}, "
        f"95% CI [{pr_ci['ci_low']:.4f}, {pr_ci['ci_high']:.4f}])"
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.plot(
        rec_c,
        prec_c,
        color=COLOR_TEAL,
        linewidth=2.2,
        label=pr_label,
    )
    ax.axhline(
        base_rate,
        color=COLOR_SLATE,
        linestyle="--",
        linewidth=1.2,
        label=f"Test base rate ({base_rate:.4f})",
    )
    ax.scatter(
        [float(test_metrics_star["recall"])],
        [float(test_metrics_star["precision"])],
        s=95,
        color=COLOR_ACCENT,
        zorder=5,
        label=(
            f"Frozen t* = {t_star:.2f} "
            f"(R={test_metrics_star['recall']:.3f}, P={test_metrics_star['precision']:.3f})"
        ),
    )
    ax.scatter(
        [float(test_metrics_050["recall"])],
        [float(test_metrics_050["precision"])],
        s=75,
        marker="s",
        color=COLOR_AMBER,
        zorder=5,
        label=(
            f"Reference t = 0.50 "
            f"(R={test_metrics_050['recall']:.3f}, P={test_metrics_050['precision']:.3f})"
        ),
    )
    ax.set_title("Final Untouched Test Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall (Class 1)")
    ax.set_ylabel("Precision (Class 1)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=ax)
    saved.append(
        _finish(
            fig,
            figures_dir / "final_test_pr_curve.png",
            boot_caption,
        )
    )

    # 4. Final Test Calibration Curve
    frac_pos, mean_pred = calibration_curve(y_test, test_prob, n_bins=10, strategy="quantile")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    ax1.plot([0, 1], [0, 1], "--", color=COLOR_SLATE, linewidth=1.2, label="Perfect calibration")
    ax1.plot(
        mean_pred,
        frac_pos,
        marker="o",
        color=COLOR_PRIMARY,
        linewidth=2.0,
        label=f"Final Model (Brier={test_metrics_star['brier_score']:.4f})",
    )
    ax1.set_title("Test Reliability Curve (10 Quantile Bins)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Default Fraction")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    ax2.hist(test_prob, bins=25, color=COLOR_PRIMARY, alpha=0.72, edgecolor="white", linewidth=0.5)
    ax2.axvline(
        t_star, color=COLOR_ACCENT, linestyle="--", linewidth=1.6, label=f"Frozen t* = {t_star:.2f}"
    )
    ax2.axvline(0.50, color=COLOR_AMBER, linestyle=":", linewidth=1.5, label="Reference t = 0.50")
    ax2.set_title("Test Predicted Probability Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Probability P(default = 1)")
    ax2.set_ylabel("Number of Test Accounts")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Final Untouched Test Calibration & Probability Distribution",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    cal_caption = (
        f"Mean predicted prob={float(np.mean(test_prob)):.4f} vs "
        f"observed test rate={base_rate:.4f} | {SOURCE}"
    )
    saved.append(
        _finish(
            fig,
            figures_dir / "final_test_calibration_curve.png",
            cal_caption,
        )
    )

    # 5. Generalization CV vs Validation vs Final Test
    metrics_plot = [
        "roc_auc",
        "pr_auc",
        "f1",
        "recall",
        "precision",
        "balanced_accuracy",
        "brier_score",
    ]
    pretty_labels = [
        "ROC-AUC",
        "PR-AUC",
        "F1 (t*)",
        "Recall (t*)",
        "Precision (t*)",
        "Bal. Acc (t*)",
        "Brier",
    ]
    x = np.arange(len(metrics_plot))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    splits = comparison_df["split"].tolist()
    palette = [COLOR_SLATE, COLOR_TEAL, COLOR_PRIMARY]
    for i, (sp, color) in enumerate(zip(splits, palette, strict=False)):
        row = comparison_df.loc[comparison_df["split"] == sp].iloc[0]
        vals = [float(row[m]) if pd.notna(row[m]) else 0.0 for m in metrics_plot]
        bars = ax.bar(
            x + (i - 1) * w,
            vals,
            width=w,
            color=color,
            edgecolor="#1A202C",
            linewidth=0.4,
            label=sp,
        )
        for bar, v in zip(bars, vals, strict=True):
            if v > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.012,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                )

    ax.set_xticks(x, pretty_labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Metric Value")
    ax.set_title(
        "Generalization Summary: Train CV vs. Validation vs. Untouched Test",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    gen_caption = (
        f"CV metrics evaluated at t=0.50 (ranking metrics threshold-free); "
        f"Val & Test hard labels at frozen t*={t_star:.2f} | {SOURCE}"
    )
    saved.append(
        _finish(
            fig,
            figures_dir / "generalization_cv_val_test.png",
            gen_caption,
        )
    )
    return saved
