"""Publication-grade Phase 08 explainability visualizations."""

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

COLOR_PRIMARY = "#1F5A8A"
COLOR_TEAL = "#2A7B76"
COLOR_ACCENT = "#C0392B"
COLOR_AMBER = "#9A6700"
COLOR_SLATE = "#4A5568"
SAVE_DPI = 180
SOURCE = (
    f"Validation set (n=4,500, test untouched) | "
    f"UCI ID 350 (Taiwan 2005) | DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)


def _finish(fig: plt.Figure, out_path: Path, caption: str, bottom_min: float = 0.055) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(78, int(fig.get_figwidth() * 13.8))
    wrapped = textwrap.fill(caption, width=max_chars)
    bottom_pad = max(bottom_min, 0.048 if wrapped.count("\n") == 0 else 0.075)
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.015, bottom_pad, 0.99, 0.945))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def plot_permutation_importance(fi_df: pd.DataFrame, out_path: Path, top_n: int = 20) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    top_pr = fi_df.sort_values("perm_pr_auc_mean", ascending=False).head(top_n).iloc[::-1]
    top_auc = fi_df.sort_values("perm_roc_auc_mean", ascending=False).head(top_n).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.8))
    ax1.barh(
        top_pr["feature"],
        top_pr["perm_pr_auc_mean"],
        xerr=top_pr["perm_pr_auc_std"],
        color=COLOR_TEAL,
        alpha=0.9,
        ecolor=COLOR_SLATE,
        capsize=2.5,
    )
    ax1.axvline(0.0, color="#1A202C", linewidth=0.9)
    ax1.set_title(f"Top {top_n} — PR-AUC Drop (Mean ± SD)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Decrease in Average Precision (PR-AUC)")
    sns.despine(ax=ax1)

    ax2.barh(
        top_auc["feature"],
        top_auc["perm_roc_auc_mean"],
        xerr=top_auc["perm_roc_auc_std"],
        color=COLOR_PRIMARY,
        alpha=0.9,
        ecolor=COLOR_SLATE,
        capsize=2.5,
    )
    ax2.axvline(0.0, color="#1A202C", linewidth=0.9)
    ax2.set_title(f"Top {top_n} — ROC-AUC Drop (Mean ± SD)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Decrease in ROC-AUC")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Global Permutation Feature Importance (10 Repeats, Held-Out Validation)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    return _finish(
        fig,
        out_path,
        f"Correlated features can share importance; read alongside grouped permutation | {SOURCE}",
    )


def plot_permutation_vs_impurity(fi_df: pd.DataFrame, out_path: Path, top_n: int = 15) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    df = fi_df.copy()
    pr_pos = df["perm_pr_auc_mean"].clip(lower=0.0)
    df["perm_share"] = pr_pos / max(float(pr_pos.sum()), 1e-12) * 100.0
    df["mdi_share"] = (
        df["mdi_impurity_importance"]
        / max(float(df["mdi_impurity_importance"].sum()), 1e-12)
        * 100.0
    )
    top = df.sort_values("perm_pr_auc_mean", ascending=False).head(top_n).iloc[::-1]

    y = np.arange(len(top))
    h = 0.38
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    ax.barh(
        y + h / 2,
        top["perm_share"],
        height=h,
        color=COLOR_TEAL,
        label="Permutation PR-AUC Share (%)",
    )
    ax.barh(
        y - h / 2,
        top["mdi_share"],
        height=h,
        color=COLOR_AMBER,
        label="Impurity MDI Share (%)",
    )
    ax.set_yticks(y, top["feature"])
    ax.set_xlabel("Normalized Share of Positive Importance (%)")
    ax.set_title(
        f"Permutation (Held-Out PR-AUC) vs. Impurity MDI Importance (Top {top_n})",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    sns.despine(ax=ax)
    return _finish(
        fig,
        out_path,
        f"Impurity MDI reflects train splits & favors continuous variables; "
        f"permutation reflects held-out ranking | {SOURCE}",
    )


def plot_grouped_permutation_importance(group_df: pd.DataFrame, out_path: Path) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    ordered = group_df.sort_values("pr_auc_drop_mean", ascending=True)
    labels = [f"{r['feature_group']} ({int(r['n_features'])})" for _, r in ordered.iterrows()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    ax1.barh(
        labels,
        ordered["pr_auc_drop_mean"],
        xerr=ordered["pr_auc_drop_std"],
        color=COLOR_TEAL,
        ecolor=COLOR_SLATE,
        capsize=3,
    )
    ax1.axvline(0.0, color="#1A202C", linewidth=0.9)
    ax1.set_title("PR-AUC Drop (Mean ± SD)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Decrease in PR-AUC")
    sns.despine(ax=ax1)

    ax2.barh(
        labels,
        ordered["roc_auc_drop_mean"],
        xerr=ordered["roc_auc_drop_std"],
        color=COLOR_PRIMARY,
        ecolor=COLOR_SLATE,
        capsize=3,
    )
    ax2.axvline(0.0, color="#1A202C", linewidth=0.9)
    ax2.set_title("ROC-AUC Drop (Mean ± SD)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Decrease in ROC-AUC")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Grouped Permutation Importance Across Correlated Feature Families (10 Repeats)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    return _finish(
        fig,
        out_path,
        f"Feature counts in parentheses; joint row shuffling prevents "
        f"within-family masking | {SOURCE}",
    )


def plot_global_tree_contributions(
    contrib_df: pd.DataFrame,
    X_eval: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
    sample_size: int = 1000,
    random_state: int = 42,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    mean_abs = contrib_df.abs().mean(axis=0).sort_values(ascending=False)
    top_feats = list(mean_abs.head(top_n).index)
    plot_feats = top_feats[::-1]

    rng = np.random.default_rng(random_state)
    n_sub = min(sample_size, len(contrib_df))
    sub_idx = rng.choice(len(contrib_df), size=n_sub, replace=False)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.6), gridspec_kw={"width_ratios": [1.0, 1.45]}
    )
    ax1.barh(plot_feats, mean_abs.loc[plot_feats].to_numpy(), color=COLOR_PRIMARY, alpha=0.9)
    ax1.set_title(f"Top {top_n} — Mean |Contribution|", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Absolute Probability Impact")
    sns.despine(ax=ax1)

    cmap = plt.get_cmap("coolwarm")
    scatter_handle = None
    for y_pos, feat in enumerate(plot_feats):
        c_vals = contrib_df[feat].to_numpy()[sub_idx]
        f_vals = X_eval[feat].to_numpy(dtype=np.float64)[sub_idx]
        finite_mask = np.isfinite(f_vals)
        ranks = np.full(len(f_vals), 0.5, dtype=np.float64)
        if np.any(finite_mask):
            ranks[finite_mask] = pd.Series(f_vals[finite_mask]).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.26, 0.26, size=len(c_vals))
        scatter_handle = ax2.scatter(
            c_vals,
            y_pos + jitter,
            c=ranks,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=9,
            alpha=0.55,
            linewidths=0.0,
        )

    ax2.axvline(0.0, color="#1A202C", linewidth=1.0, linestyle="--")
    ax2.set_yticks(np.arange(len(plot_feats)), plot_feats)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Saabas Tree-Path Contribution to P(default = 1)")
    ax2.set_title(
        f"Contribution Direction (n = {n_sub:,} Validation Sample)",
        fontsize=11,
        fontweight="bold",
    )
    if scatter_handle is not None:
        cbar = fig.colorbar(scatter_handle, ax=ax2, pad=0.02)
        cbar.set_label("Feature Value Percentile (Low → High)")
    sns.despine(ax=ax2)

    fig.suptitle(
        "Global Exact Saabas Tree-Path Contributions (Pure-NumPy Alternative to SHAP)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    return _finish(
        fig,
        out_path,
        f"shap package absent; Saabas decomposes exact path deltas (differs from TreeSHAP "
        f"coalition averaging) | {SOURCE}",
    )


def plot_local_explanation_cases(cases: list[dict[str, Any]], out_path: Path) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    n = len(cases)
    ncols = 3
    nrows = max(1, (n + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.4, 4.7 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    pretty_types = {
        "high_conf_true_positive": "High-Conf TP",
        "high_conf_true_negative": "High-Conf TN",
        "high_conf_false_positive": "High-Conf FP",
        "high_conf_false_negative": "High-Conf FN",
        "low_conf_above_threshold": "Borderline (≥ t*)",
        "low_conf_below_threshold": "Borderline (< t*)",
    }

    for ax, case in zip(axes_flat, cases, strict=False):
        pos_items = case["top_risk_increasing_features"][:3]
        neg_items = case["top_risk_decreasing_features"][:3]
        combined = sorted(
            pos_items + neg_items, key=lambda d: abs(float(d["contribution"])), reverse=False
        )
        labels = [
            f"{d['feature']} ({d['feature_value']:.2g})"
            if d["feature_value"] is not None
            else f"{d['feature']} (NaN)"
            for d in combined
        ]
        vals = [float(d["contribution"]) for d in combined]
        colors = [COLOR_ACCENT if v >= 0 else COLOR_TEAL for v in vals]
        ax.barh(labels, vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="#1A202C", linewidth=0.9)
        title_label = pretty_types.get(case["case_type"], case["case_type"])
        ax.set_title(
            f"{case['case_id']}: {title_label} [{case['anonymized_row_ref']}]\n"
            f"p={case['predicted_probability']:.3f} | pred={case['predicted_class']} "
            f"| actual={case['actual_class']} (t*={case['threshold']:.2f})",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.tick_params(axis="y", labelsize=7.6)
        ax.tick_params(axis="x", labelsize=7.6)
        ax.set_xlabel("Δ P(default = 1)", fontsize=8.0)
        sns.despine(ax=ax)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(
        "Local Saabas Tree-Path Explanations — 6 Representative Anonymized Validation Cases",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    return _finish(
        fig,
        out_path,
        f"Red = raises P(default=1), Teal = lowers P(default=1); "
        f"associative splits, not causal proof | {SOURCE}",
        bottom_min=0.05,
    )
