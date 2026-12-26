"""Phase 06 controlled visualization suite (baseline vs optimized, CV stability, calibration)."""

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

from src.config import DATASET_DOI, DATASET_LICENSE  # noqa: E402

COLOR_BASE = "#718096"
COLOR_OPT = "#1F5A8A"
COLOR_OPT_BAL = "#2A7B76"
COLOR_VAL = "#C0392B"
SAVE_DPI = 180
CAPTION = (
    "Phase 06 optimization (5-fold train-only CV, refit=PR-AUC, threshold=0.50, test untouched) | "
    f"UCI ID: 350 | DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)


def _finish(fig: plt.Figure, out_path: Path, caption: str = CAPTION) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(76, int(fig.get_figwidth() * 14.0))
    wrapped = textwrap.fill(caption, width=max_chars)
    bottom_pad = 0.045 if wrapped.count("\n") == 0 else 0.072
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.02, bottom_pad, 0.99, 0.955))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def _plot_paired_metric(
    paired_df: pd.DataFrame,
    metric: str,
    title: str,
    xlabel: str,
    out_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    labels = paired_df["pair_label"].tolist()
    base_vals = paired_df[f"baseline_{metric}"].astype(float).to_numpy()
    opt_vals = paired_df[f"optimized_{metric}"].astype(float).to_numpy()
    y = np.arange(len(labels))
    h = 0.36

    b1 = ax.barh(y - h / 2.0, base_vals, height=h, color=COLOR_BASE, label="Phase 05 Baseline")
    b2 = ax.barh(y + h / 2.0, opt_vals, height=h, color=COLOR_OPT, label="Phase 06 Optimized")
    for bar, v in zip(b1, base_vals, strict=True):
        ax.text(
            v + 0.008, bar.get_y() + bar.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=8
        )
    for bar, v in zip(b2, opt_vals, strict=True):
        ax.text(
            v + 0.008,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    max_x = float(max(base_vals.max(), opt_vals.max()))
    ax.set_xlim(0.0, max(0.85, max_x * 1.18))
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)
    return _finish(fig, out_path)


def _plot_cv_stability(cv_fold_records: list[dict[str, Any]], out_path: Path) -> Path:
    df_folds = pd.DataFrame(cv_fold_records)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
    order = df_folds["model_name"].drop_duplicates().tolist()

    for ax, col, title in (
        (ax1, "pr_auc", "5-Fold CV PR-AUC (Average Precision)"),
        (ax2, "roc_auc", "5-Fold CV ROC-AUC"),
    ):
        sns.boxplot(
            data=df_folds,
            y="model_name",
            x=col,
            order=order,
            color="#90CDF4",
            fliersize=0,
            width=0.52,
            ax=ax,
        )
        sns.stripplot(
            data=df_folds,
            y="model_name",
            x=col,
            order=order,
            color=COLOR_OPT,
            size=5,
            jitter=0.1,
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("")
        ax.set_xlabel(col.upper().replace("_", "-"))
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax)

    fig.suptitle(
        "Cross-Validation Fold-Level Stability (Optimized Pipelines, Train Only)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    return _finish(fig, out_path)


def _plot_train_vs_val_opt(opt_df: pd.DataFrame, out_path: Path) -> Path:
    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("f1", "F1-Score"),
        ("recall", "Recall (Class 1)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.9), sharey=True)
    y = np.arange(len(opt_df))
    h = 0.36
    names = opt_df["short_name"].tolist()

    for ax, (m, label) in zip(axes, metrics, strict=True):
        ax.barh(y - h / 2.0, opt_df[f"train_{m}"], height=h, color=COLOR_OPT, label="Train")
        ax.barh(y + h / 2.0, opt_df[f"val_{m}"], height=h, color=COLOR_VAL, label="Validation")
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.02)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax)

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_OPT, label="Train (n = 21,000)"),
            Patch(facecolor=COLOR_VAL, label="Validation (n = 4,500)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Optimized Models: Training vs. Validation Performance (t = 0.50)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.012, CAPTION, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.02, 0.055, 0.99, 0.88))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def _plot_generalization_gaps(paired_df: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), sharey=True)
    labels = paired_df["pair_label"].tolist()
    y = np.arange(len(labels))
    h = 0.36

    for ax, metric, title in (
        (ax1, "roc_auc", "ROC-AUC Gap (Train - Validation)"),
        (ax2, "pr_auc", "PR-AUC Gap (Train - Validation)"),
    ):
        b_gap = paired_df[f"baseline_gap_{metric}"].astype(float).to_numpy()
        o_gap = paired_df[f"optimized_gap_{metric}"].astype(float).to_numpy()
        bars_b = ax.barh(y - h / 2.0, b_gap, height=h, color=COLOR_BASE, label="Phase 05 Baseline")
        bars_o = ax.barh(
            y + h / 2.0, o_gap, height=h, color=COLOR_OPT_BAL, label="Phase 06 Optimized"
        )
        for bar, v in zip(bars_b, b_gap, strict=True):
            ax.text(
                v + 0.004,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:+.4f}",
                va="center",
                fontsize=7.8,
            )
        for bar, v in zip(bars_o, o_gap, strict=True):
            ax.text(
                v + 0.004,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:+.4f}",
                va="center",
                fontsize=7.8,
                fontweight="bold",
            )
        ax.axvline(0.0, color="#1A202C", linewidth=0.8)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(
            min(-0.01, float(min(b_gap.min(), o_gap.min())) - 0.02),
            float(max(b_gap.max(), o_gap.max())) * 1.28,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Train minus Validation (lower = tighter generalization)")
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax)

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_BASE, label="Phase 05 Baseline"),
            Patch(facecolor=COLOR_OPT_BAL, label="Phase 06 Optimized"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Generalization Gap Reduction: Baseline vs. Optimized Pipelines",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.012, CAPTION, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.02, 0.055, 0.99, 0.88))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def _plot_calibration_and_probs(
    y_val: np.ndarray[Any, Any],
    prob_map: dict[str, np.ndarray[Any, Any]],
    brier_map: dict[str, float],
    out_path: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    ax1.plot(
        [0, 1], [0, 1], linestyle="--", color="#4A5568", linewidth=1.2, label="Perfect calibration"
    )
    palette = ["#1F5A8A", "#C0392B", "#2A7B76", "#9A6700", "#6B46C1", "#2F855A"]

    for (label, probs), color in zip(prob_map.items(), palette, strict=False):
        frac_pos, mean_pred = calibration_curve(y_val, probs, n_bins=10, strategy="quantile")
        brier = brier_map[label]
        ax1.plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=1.8,
            color=color,
            label=f"{label} (Brier={brier:.4f})",
        )
        sns.kdeplot(probs, ax=ax2, color=color, linewidth=1.6, clip=(0, 1), label=label)

    ax1.set_title("Validation Reliability Curve (10 Quantile Bins)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Default Probability")
    ax1.set_ylabel("Observed Default Fraction")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    ax2.axvline(
        0.50, color="#1A202C", linestyle="--", linewidth=1.2, label="Fixed threshold (0.50)"
    )
    ax2.set_title(
        "Predicted Probability Distributions (Validation)", fontsize=11, fontweight="bold"
    )
    ax2.set_xlabel("Predicted Probability P(default = 1)")
    ax2.set_ylabel("Density")
    ax2.set_xlim(0, 1)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Read-Only Probability Quality Diagnostic (No Calibration Applied Yet)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    return _finish(fig, out_path)


def generate_phase06_figures(
    paired_df: pd.DataFrame,
    opt_summary_df: pd.DataFrame,
    cv_fold_records: list[dict[str, Any]],
    y_val: np.ndarray[Any, Any],
    prob_map: dict[str, np.ndarray[Any, Any]],
    brier_map: dict[str, float],
    figures_dir: Path,
) -> list[Path]:
    """Generate all 9 Phase 06 figures from verified experimental outputs."""
    sns.set_theme(style="whitegrid", context="notebook")
    return [
        _plot_paired_metric(
            paired_df,
            "f1",
            "Baseline vs. Optimized F1-Score (Validation, t = 0.50)",
            "F1-Score (Class 1)",
            figures_dir / "f1_baseline_vs_optimized.png",
        ),
        _plot_paired_metric(
            paired_df,
            "recall",
            "Baseline vs. Optimized Recall (Validation, t = 0.50)",
            "Recall / TPR (Class 1)",
            figures_dir / "recall_baseline_vs_optimized.png",
        ),
        _plot_paired_metric(
            paired_df,
            "precision",
            "Baseline vs. Optimized Precision (Validation, t = 0.50)",
            "Precision (Class 1)",
            figures_dir / "precision_baseline_vs_optimized.png",
        ),
        _plot_paired_metric(
            paired_df,
            "roc_auc",
            "Baseline vs. Optimized ROC-AUC (Validation Ranking)",
            "ROC-AUC",
            figures_dir / "roc_auc_comparison.png",
        ),
        _plot_paired_metric(
            paired_df,
            "pr_auc",
            "Baseline vs. Optimized PR-AUC / Average Precision (Validation)",
            "PR-AUC / Average Precision",
            figures_dir / "pr_auc_comparison.png",
        ),
        _plot_cv_stability(cv_fold_records, figures_dir / "cv_stability_boxplot.png"),
        _plot_train_vs_val_opt(opt_summary_df, figures_dir / "train_vs_validation_comparison.png"),
        _plot_generalization_gaps(paired_df, figures_dir / "generalization_gap_comparison.png"),
        _plot_calibration_and_probs(
            y_val, prob_map, brier_map, figures_dir / "calibration_and_prob_quality.png"
        ),
    ]
