"""Publication-grade Phase 08 fairness visualizations (all raw groups shown with n=)."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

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
    f"Frozen P06-05 model at t*=0.29 | UCI ID 350 (Taiwan 2005) | "
    f"DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)
RAW_ATTRS: tuple[tuple[str, str], ...] = (
    ("SEX", "SEX (Recorded Binary Code)"),
    ("EDUCATION", "EDUCATION (Original Encoding)"),
    ("MARRIAGE", "MARRIAGE (Original Encoding)"),
    ("AGE_BAND", "AGE Bands (Years)"),
)


def _finish(fig: plt.Figure, out_path: Path, caption: str, bottom_min: float = 0.06) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(80, int(fig.get_figwidth() * 13.6))
    wrapped = textwrap.fill(caption, width=max_chars)
    bottom_pad = max(bottom_min, 0.05 if wrapped.count("\n") == 0 else 0.075)
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.015, bottom_pad, 0.99, 0.945))
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def _format_labels(sub: pd.DataFrame) -> list[str]:
    labels: list[str] = []
    for _, r in sub.iterrows():
        n = int(r["n"])
        flag = "*" if bool(r["small_sample_flag"]) else ""
        short = str(r["group"]).replace("Undocumented", "Undoc.")
        labels.append(f"{short}{flag}\n(n={n:,})")
    return labels


def _plot_single_rate_grid(
    test_df: pd.DataFrame,
    *,
    metric_col: str,
    ci_low_col: str,
    ci_high_col: str,
    overall_value: float,
    overall_label: str,
    ylabel: str,
    title: str,
    color: str,
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    for ax, (attr, pretty) in zip(axes.ravel(), RAW_ATTRS, strict=True):
        sub = test_df.loc[(test_df["attribute"] == attr) & (~test_df["absent_in_split"])].copy()
        labels = _format_labels(sub)
        raw_vals = sub[metric_col].to_numpy(dtype=np.float64)
        raw_lo = sub[ci_low_col].to_numpy(dtype=np.float64)
        raw_hi = sub[ci_high_col].to_numpy(dtype=np.float64)
        is_valid = np.isfinite(raw_vals)
        vals = np.where(is_valid, raw_vals * 100.0, 0.0)
        lo = np.where(is_valid & np.isfinite(raw_lo), raw_lo * 100.0, vals)
        hi = np.where(is_valid & np.isfinite(raw_hi), raw_hi * 100.0, vals)
        err_low = np.maximum(0.0, vals - lo)
        err_high = np.maximum(0.0, hi - vals)
        bar_colors = [
            "#A0AEC0" if bool(f) else color for f in sub["small_sample_flag"].astype(bool)
        ]

        x = np.arange(len(sub))
        bars = ax.bar(
            x,
            vals,
            color=bar_colors,
            edgecolor="#1A202C",
            linewidth=0.45,
        )
        valid_x = x[is_valid]
        if len(valid_x) > 0:
            ax.errorbar(
                valid_x,
                vals[is_valid],
                yerr=np.vstack([err_low[is_valid], err_high[is_valid]]),
                fmt="none",
                ecolor=COLOR_SLATE,
                capsize=3,
                lw=1.0,
            )
        ax.axhline(
            overall_value * 100.0,
            color=COLOR_ACCENT,
            linestyle="--",
            linewidth=1.3,
            label=f"{overall_label} ({overall_value * 100.0:.1f}%)",
        )
        for bar, v, h, ok in zip(bars, vals, err_high, is_valid, strict=True):
            if ok:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(110.0, v + h + 2.5),
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#1A202C",
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    3.0,
                    "N/A\n(0 denom.)",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#4A5568",
                )
        ax.set_xticks(x, labels, fontsize=7.6)
        ax.set_ylim(0, 126)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(pretty, fontsize=10.8, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    return _finish(
        fig,
        out_path,
        f"Untouched test set (n=4,500) | Gray bars with * mark small-sample groups "
        f"(n<100 or pos/neg<20); absent codes omitted from bars | 95% Wilson CIs | {SOURCE}",
    )


def _plot_paired_rate_grid(
    test_df: pd.DataFrame,
    *,
    col_a: str,
    label_a: str,
    color_a: str,
    col_b: str,
    label_b: str,
    color_b: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.4))
    w = 0.37
    for ax, (attr, pretty) in zip(axes.ravel(), RAW_ATTRS, strict=True):
        sub = test_df.loc[(test_df["attribute"] == attr) & (~test_df["absent_in_split"])].copy()
        labels = _format_labels(sub)
        x = np.arange(len(sub))
        raw_a = sub[col_a].to_numpy(dtype=np.float64)
        raw_b = sub[col_b].to_numpy(dtype=np.float64)
        ok_a = np.isfinite(raw_a)
        ok_b = np.isfinite(raw_b)
        va = np.where(ok_a, raw_a * 100.0, 0.0)
        vb = np.where(ok_b, raw_b * 100.0, 0.0)

        ba = ax.bar(
            x - w / 2, va, width=w, color=color_a, edgecolor="#1A202C", lw=0.4, label=label_a
        )
        bb = ax.bar(
            x + w / 2, vb, width=w, color=color_b, edgecolor="#1A202C", lw=0.4, label=label_b
        )
        for bar, v, ok in zip(ba, va, ok_a, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                (v + 1.8) if ok else 2.2,
                f"{v:.1f}" if ok else "N/A",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#1A202C" if ok else "#4A5568",
            )
        for bar, v, ok in zip(bb, vb, ok_b, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                (v + 1.8) if ok else 2.2,
                f"{v:.1f}" if ok else "N/A",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#1A202C" if ok else "#4A5568",
            )
        ax.set_xticks(x, labels, fontsize=7.6)
        ax.set_ylim(0, 126)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(pretty, fontsize=10.8, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    return _finish(
        fig,
        out_path,
        f"Untouched test set (n=4,500) | * marks small-sample groups (n<100 or pos/neg<20); "
        f"bar values in % | {SOURCE}",
    )


def plot_fairness_disparity_summary(disp_df: pd.DataFrame, out_path: Path) -> Path:
    """Compare raw-attribute disparity metrics across Test vs. Validation splits."""
    sns.set_theme(style="whitegrid", context="notebook")
    raw_order = ["SEX", "EDUCATION", "MARRIAGE", "AGE_BAND"]
    metrics = [
        ("demographic_parity_diff", "Demographic Parity Diff (PPR)"),
        ("equal_opportunity_diff", "Equal Opportunity Diff (TPR)"),
        ("fpr_diff", "False Positive Rate Diff (FPR)"),
        ("fnr_diff", "False Negative Rate Diff (FNR)"),
        ("equalized_odds_max_diff", "Equalized Odds Max Diff"),
        ("demographic_parity_ratio", "Demographic Parity Ratio (min/max)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6))
    x = np.arange(len(raw_order))
    w = 0.35

    for ax, (mcol, mlabel) in zip(axes.ravel(), metrics, strict=True):
        t_vals = []
        v_vals = []
        for attr in raw_order:
            tr = disp_df.loc[(disp_df["split"] == "test") & (disp_df["attribute"] == attr)]
            vr = disp_df.loc[(disp_df["split"] == "validation") & (disp_df["attribute"] == attr)]
            tv = float(tr[mcol].iloc[0]) if len(tr) and pd.notna(tr[mcol].iloc[0]) else 0.0
            vv = float(vr[mcol].iloc[0]) if len(vr) and pd.notna(vr[mcol].iloc[0]) else 0.0
            t_vals.append(tv)
            v_vals.append(vv)

        bt = ax.bar(x - w / 2, t_vals, width=w, color=COLOR_PRIMARY, label="Test (n=4,500)")
        bv = ax.bar(x + w / 2, v_vals, width=w, color=COLOR_TEAL, label="Validation (n=4,500)")
        for bar, val in zip(list(bt) + list(bv), t_vals + v_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

        if mcol == "demographic_parity_ratio":
            ax.axhline(
                0.80,
                color=COLOR_ACCENT,
                linestyle="--",
                linewidth=1.2,
                label="0.80 context ref.",
            )
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, max(0.32, max(t_vals + v_vals, default=0.2) * 1.32))

        ax.set_xticks(x, ["SEX", "EDU*", "MAR*", "AGE"], fontsize=8.8)
        ax.set_title(mlabel, fontsize=10.3, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)

    fig.suptitle(
        "Fairness Disparity Summary Across Well-Powered Groups (Test vs. Validation Stability)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    return _finish(
        fig,
        out_path,
        f"*EDU/MAR exclude small-sample codes (n<100 or pos/neg<20) from max-min span; "
        f"0.80 dashed line is context only, NOT legal compliance | {SOURCE}",
    )


def generate_all_fairness_plots(
    metrics_df: pd.DataFrame,
    disparity_df: pd.DataFrame,
    vis_dir: Path,
    *,
    overall_test: dict[str, float],
) -> list[Path]:
    """Generate all 7 required fairness audit charts strictly from frozen metrics."""
    test_df = metrics_df.loc[metrics_df["split"] == "test"].copy()
    saved = [
        _plot_single_rate_grid(
            test_df,
            metric_col="default_prevalence",
            ci_low_col="prev_ci_low",
            ci_high_col="prev_ci_high",
            overall_value=overall_test["prevalence"],
            overall_label="Overall Test Base Rate",
            ylabel="Default Prevalence (%)",
            title="Observed Default Prevalence by Demographic Group (Test Set)",
            color=COLOR_SLATE,
            out_path=vis_dir / "default_prevalence_by_group.png",
        ),
        _plot_paired_rate_grid(
            test_df,
            col_a="default_prevalence",
            label_a="Observed Default Rate",
            color_a=COLOR_SLATE,
            col_b="predicted_default_rate",
            label_b="Predicted Default Rate (t*=0.29)",
            color_b=COLOR_PRIMARY,
            ylabel="Rate (%)",
            title="Observed Prevalence vs. Predicted Default Rate by Group (Test Set)",
            out_path=vis_dir / "predicted_default_rate_by_group.png",
        ),
        _plot_single_rate_grid(
            test_df,
            metric_col="recall_tpr",
            ci_low_col="tpr_ci_low",
            ci_high_col="tpr_ci_high",
            overall_value=overall_test["recall"],
            overall_label="Overall Test Recall",
            ylabel="Recall / TPR (%)",
            title="Recall (True Positive Rate) by Demographic Group (Test Set)",
            color=COLOR_TEAL,
            out_path=vis_dir / "recall_by_group.png",
        ),
        _plot_single_rate_grid(
            test_df,
            metric_col="fpr",
            ci_low_col="fpr_ci_low",
            ci_high_col="fpr_ci_high",
            overall_value=overall_test["fpr"],
            overall_label="Overall Test FPR",
            ylabel="False Positive Rate (%)",
            title="False Positive Rate (FPR) by Demographic Group (Test Set)",
            color=COLOR_AMBER,
            out_path=vis_dir / "fpr_by_group.png",
        ),
        _plot_single_rate_grid(
            test_df,
            metric_col="fnr",
            ci_low_col="fnr_ci_low",
            ci_high_col="fnr_ci_high",
            overall_value=overall_test["fnr"],
            overall_label="Overall Test FNR",
            ylabel="False Negative Rate (%)",
            title="False Negative Rate (FNR) by Demographic Group (Test Set)",
            color=COLOR_ACCENT,
            out_path=vis_dir / "fnr_by_group.png",
        ),
        _plot_paired_rate_grid(
            test_df,
            col_a="accuracy",
            label_a="Accuracy",
            color_a=COLOR_PRIMARY,
            col_b="precision",
            label_b="Precision (Class 1)",
            color_b=COLOR_TEAL,
            ylabel="Score (%)",
            title="Accuracy & Precision by Demographic Group (Test Set)",
            out_path=vis_dir / "accuracy_precision_by_group.png",
        ),
        plot_fairness_disparity_summary(
            disparity_df, vis_dir / "fairness_disparity_summary.png"
        ),
    ]
    return saved
