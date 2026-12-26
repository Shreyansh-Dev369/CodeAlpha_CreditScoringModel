"""Unified model-comparison tables and Phase 05 evaluation charts."""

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

from src.config import DATASET_DOI, DATASET_LICENSE  # noqa: E402

COLOR_TRAIN = "#1F5A8A"
COLOR_VAL = "#C0392B"
COLOR_UNWEIGHTED = "#1F5A8A"
COLOR_BALANCED = "#2A7B76"
COLOR_DUMMY = "#718096"
SAVE_DPI = 180
CAPTION = (
    "Phase 05 baseline comparison (no tuning, threshold = 0.50, final test untouched) | "
    f"UCI ID: 350 | DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)


def _bar_color(model_name: str) -> str:
    low = model_name.lower()
    if "dummy" in low:
        return COLOR_DUMMY
    if "balanced" in low:
        return COLOR_BALANCED
    return COLOR_UNWEIGHTED


def _finish(fig: plt.Figure, out_path: Path, caption: str = CAPTION) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(72, int(fig.get_figwidth() * 14.0))
    wrapped = textwrap.fill(caption, width=max_chars)
    bottom_pad = 0.045 if wrapped.count("\n") == 0 else 0.072
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.025, bottom_pad, 0.99, 0.96))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def build_comparison_table(results: list[dict[str, Any]], *, split: str) -> pd.DataFrame:
    """Build a unified comparison DataFrame for either 'train' or 'validation'."""
    rows: list[dict[str, Any]] = []
    for res in results:
        m = res[f"{split}_metrics"]
        rows.append(
            {
                "experiment_id": res["experiment_id"],
                "model_name": res["model_name"],
                "class_weight_mode": res["class_weight_mode"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "balanced_accuracy": m["balanced_accuracy"],
                "specificity": m["specificity"],
                "mcc": m["mcc"],
                "brier_score": m["brier_score"],
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
            }
        )
    return pd.DataFrame(rows)


def _plot_single_metric(
    val_df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    out_path: Path,
    *,
    reference_line: float | None = None,
    reference_label: str | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(10.8, 5.5))
    names = val_df["model_name"].tolist()
    vals = val_df[metric].astype(float).to_numpy()
    colors = [_bar_color(n) for n in names]
    bars = ax.barh(names, vals, color=colors, edgecolor="#1A202C", linewidth=0.5)
    ax.invert_yaxis()

    for bar, v in zip(bars, vals, strict=True):
        ax.text(
            v + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1A202C",
        )

    from matplotlib.patches import Patch

    legend_handles: list[Any] = [
        Patch(facecolor=COLOR_DUMMY, edgecolor="#1A202C", label="Dummy baseline"),
        Patch(facecolor=COLOR_UNWEIGHTED, edgecolor="#1A202C", label="Unweighted baseline"),
        Patch(facecolor=COLOR_BALANCED, edgecolor="#1A202C", label="class_weight='balanced'"),
    ]
    if reference_line is not None:
        line_handle = ax.axvline(
            reference_line,
            color=COLOR_VAL,
            linestyle="--",
            linewidth=1.4,
            label=reference_label or f"Reference: {reference_line:.4f}",
        )
        legend_handles.append(line_handle)

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.11),
        ncol=len(legend_handles),
        fontsize=8.2,
        frameon=False,
    )
    ax.set_xlim(0.0, max(1.06, float(np.nanmax(vals)) * 1.18))
    ax.set_xlabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=28)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)
    return _finish(fig, out_path)


def _plot_confusion_matrices(val_df: pd.DataFrame, out_path: Path) -> Path:
    n_models = len(val_df)
    n_cols = 4
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.4, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (_, row) in zip(axes_flat, val_df.iterrows(), strict=False):
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = (cm / row_sums) * 100.0
        labels = np.array(
            [
                [f"{cm[0, 0]:,}\n({cm_pct[0, 0]:.1f}%)", f"{cm[0, 1]:,}\n({cm_pct[0, 1]:.1f}%)"],
                [f"{cm[1, 0]:,}\n({cm_pct[1, 0]:.1f}%)", f"{cm[1, 1]:,}\n({cm_pct[1, 1]:.1f}%)"],
            ]
        )
        sns.heatmap(
            cm_pct,
            annot=labels,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            linewidths=0.6,
            linecolor="white",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax,
        )
        ax.set_title(str(row["model_name"]), fontsize=9.5, fontweight="bold")

    for ax in axes_flat[n_models:]:
        ax.axis("off")

    fig.suptitle(
        "Validation Confusion Matrices (Threshold = 0.50, Counts & Row %)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.012, CAPTION, ha="center", va="bottom", fontsize=7.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.945))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def _plot_train_vs_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    metrics = [
        ("accuracy", "Accuracy"),
        ("recall", "Recall (Class 1)"),
        ("f1", "F1-Score (Class 1)"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC (Avg Prec)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17.2, 5.2), sharey=True)
    y = np.arange(len(val_df))
    h = 0.36
    short_names = [
        n.replace("DummyClassifier", "Dummy")
        .replace("LogisticRegression", "LogReg")
        .replace("DecisionTree", "DTree")
        .replace("RandomForest", "RF")
        .replace(" (unweighted, depth=8)", " (d=8)")
        .replace(" (balanced, depth=8)", " (bal, d=8)")
        .replace(" (unweighted, 200 trees)", " (200t)")
        .replace(" (balanced, 200 trees)", " (bal, 200t)")
        .replace(" (unweighted)", "")
        .replace(" (balanced)", " (bal)")
        for n in val_df["model_name"].tolist()
    ]

    for ax, (col, label) in zip(axes, metrics, strict=True):
        ax.barh(
            y - h / 2.0, train_df[col].astype(float), height=h, color=COLOR_TRAIN, label="Train"
        )
        ax.barh(
            y + h / 2.0, val_df[col].astype(float), height=h, color=COLOR_VAL, label="Validation"
        )
        ax.set_yticks(y, short_names)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.02)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax)

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_TRAIN, label="Train (n = 21,000)"),
            Patch(facecolor=COLOR_VAL, label="Validation (n = 4,500)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Training vs. Validation Performance (Generalization & Overfitting Check)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.012, CAPTION, ha="center", va="bottom", fontsize=7.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.89))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def generate_phase05_figures(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate all 8 required Phase 05 comparison visualizations."""
    sns.set_theme(style="whitegrid", context="notebook")
    val_pos_rate = float(val_df["tp"].iloc[0] + val_df["fn"].iloc[0]) / float(
        val_df["tn"].iloc[0] + val_df["fp"].iloc[0] + val_df["fn"].iloc[0] + val_df["tp"].iloc[0]
    )
    majority_baseline = max(val_pos_rate, 1.0 - val_pos_rate)

    saved: list[Path] = [
        _plot_single_metric(
            val_df,
            "accuracy",
            "Validation Accuracy Comparison (Threshold = 0.50)",
            "Accuracy",
            figures_dir / "accuracy_comparison.png",
            reference_line=majority_baseline,
            reference_label=f"Majority baseline ({majority_baseline:.4f})",
        ),
        _plot_single_metric(
            val_df,
            "precision",
            "Validation Precision Comparison — Default Class 1 (t = 0.50)",
            "Precision (Class 1)",
            figures_dir / "precision_comparison.png",
        ),
        _plot_single_metric(
            val_df,
            "recall",
            "Validation Recall Comparison — Default Class 1 (t = 0.50)",
            "Recall / TPR (Class 1)",
            figures_dir / "recall_comparison.png",
        ),
        _plot_single_metric(
            val_df,
            "f1",
            "Validation F1-Score Comparison — Default Class 1 (t = 0.50)",
            "F1-Score (Class 1)",
            figures_dir / "f1_comparison.png",
        ),
        _plot_single_metric(
            val_df,
            "roc_auc",
            "Validation ROC-AUC Comparison (Probability Ranking)",
            "ROC-AUC",
            figures_dir / "roc_auc_comparison.png",
            reference_line=0.50,
            reference_label="Random / dummy (0.5000)",
        ),
        _plot_single_metric(
            val_df,
            "pr_auc",
            "Validation PR-AUC (Average Precision) Comparison",
            "PR-AUC / Average Precision",
            figures_dir / "pr_auc_comparison.png",
            reference_line=val_pos_rate,
            reference_label=f"Val base rate ({val_pos_rate:.4f})",
        ),
        _plot_confusion_matrices(val_df, figures_dir / "confusion_matrices.png"),
        _plot_train_vs_validation(
            train_df, val_df, figures_dir / "train_vs_validation_comparison.png"
        ),
    ]
    return saved
