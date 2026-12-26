"""Publication-grade Matplotlib visualizations styled with Credit Risk Studio tokens."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.app.config import FAMILY_DISPLAY_NAMES, FEATURE_DISPLAY_NAMES
from src.app.design_tokens import CHART_TOKENS
from src.app.interactive_widgets import format_feature_value_human


def _apply_base_style(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor(CHART_TOKENS["bg"])
    ax.set_facecolor(CHART_TOKENS["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHART_TOKENS["axis"])
    ax.spines["bottom"].set_color(CHART_TOKENS["axis"])
    ax.tick_params(colors=CHART_TOKENS["ink_secondary"], labelsize=8.5)
    ax.set_axisbelow(True)


def render_probability_bar_figure(probability: float, threshold: float) -> plt.Figure:
    """Horizontal risk gauge distinguishing continuous probability from threshold cutoff."""
    p_pct = max(0.0, min(100.0, probability * 100.0))
    t_pct = max(0.0, min(100.0, threshold * 100.0))
    is_high = probability >= threshold
    fill_color = CHART_TOKENS["high"] if is_high else CHART_TOKENS["low"]

    fig, ax = plt.subplots(figsize=(8.0, 1.85), dpi=160)
    fig.patch.set_facecolor(CHART_TOKENS["bg"])
    ax.set_facecolor(CHART_TOKENS["bg"])

    # Soft semantic background zones showing classification regions around t*
    ax.barh([0], [t_pct], left=0.0, height=0.42, color=CHART_TOKENS["low_bg"], edgecolor="none")
    ax.barh(
        [0],
        [100.0 - t_pct],
        left=t_pct,
        height=0.42,
        color=CHART_TOKENS["high_bg"],
        edgecolor="none",
    )
    # Filled estimated probability bar
    ax.barh([0], [p_pct], left=0.0, height=0.22, color=fill_color, edgecolor="none", zorder=3)
    # Marker dot at exact probability
    ax.scatter([p_pct], [0], s=64, color=fill_color, edgecolor="white", linewidth=1.6, zorder=5)
    # Threshold reference line
    ax.plot(
        [t_pct, t_pct],
        [-0.31, 0.31],
        color=CHART_TOKENS["primary"],
        linestyle="--",
        linewidth=1.8,
        zorder=4,
    )
    ax.text(
        t_pct,
        0.37,
        f"Frozen threshold  t* = {t_pct:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=CHART_TOKENS["primary"],
        bbox={"facecolor": CHART_TOKENS["bg"], "edgecolor": "none", "pad": 1.2},
    )
    label_x = min(max(p_pct, 8.0), 92.0)
    ax.text(
        label_x,
        -0.37,
        f"Estimate: {p_pct:.1f}%",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=fill_color,
    )
    ax.text(
        t_pct / 2.0,
        -0.63,
        "Lower-risk zone",
        ha="center",
        va="top",
        fontsize=7.6,
        color=CHART_TOKENS["low"],
    )
    ax.text(
        t_pct + (100.0 - t_pct) / 2.0,
        -0.63,
        "Higher-risk zone",
        ha="center",
        va="top",
        fontsize=7.6,
        color=CHART_TOKENS["high"],
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.82, 0.72)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", colors=CHART_TOKENS["ink_muted"], labelsize=8.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(CHART_TOKENS["axis"])
    fig.tight_layout(pad=0.8)
    return fig


def render_local_drivers_figure(
    top_inc: list[dict[str, Any]],
    top_dec: list[dict[str, Any]],
    base_value: float,
    predicted_prob: float,
    *,
    title: str | None = None,
) -> plt.Figure:
    """Diverging horizontal bar chart for exact Saabas tree-path contributions."""
    combined = sorted(
        list(top_inc[:4]) + list(top_dec[:4]),
        key=lambda d: abs(float(str(d["contribution"]))),
    )
    labels: list[str] = []
    vals: list[float] = []
    for d in combined:
        feat = str(d["feature"])
        friendly = FEATURE_DISPLAY_NAMES.get(feat, feat)
        fv = d.get("feature_value")
        num_val: float | int | None = float(fv) if isinstance(fv, (int, float)) else None
        val_txt = format_feature_value_human(feat, num_val)
        labels.append(f"{friendly}  [{val_txt}]")
        vals.append(float(str(d["contribution"])))

    colors = [CHART_TOKENS["high"] if v >= 0 else CHART_TOKENS["low"] for v in vals]
    fig_h = max(2.8, 0.44 * len(combined) + 1.15)
    fig, ax = plt.subplots(figsize=(8.0, fig_h), dpi=160)
    _apply_base_style(ax, fig)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, height=0.62, color=colors, edgecolor="none", alpha=0.92)
    ax.axvline(0.0, color=CHART_TOKENS["ink"], linewidth=0.95)

    max_abs = max((abs(v) for v in vals), default=0.05)
    pad = max_abs * 0.24
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for bar, v in zip(bars, vals, strict=True):
        offset = max_abs * 0.025
        x_txt = v + offset if v >= 0 else v - offset
        ha = "left" if v >= 0 else "right"
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=7.8,
            color=CHART_TOKENS["ink_secondary"],
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.3, color=CHART_TOKENS["ink"])
    ax.set_xlabel(
        "Contribution to estimated default probability (percentage-point scale: 0.10 = 10 pp)",
        fontsize=8.3,
        color=CHART_TOKENS["ink_muted"],
    )
    heading = title or (
        f"Base prior {base_value * 100.0:.1f}% to estimate {predicted_prob * 100.0:.1f}%  "
        "(Terracotta increases risk; forest green lowers risk)"
    )
    ax.set_title(
        heading,
        fontsize=9.3,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="x", color=CHART_TOKENS["grid"], linewidth=0.7)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=1.0)
    return fig


def render_threshold_tradeoff_figure(
    sweep_df: pd.DataFrame,
    frozen_threshold: float,
    inspect_threshold: float,
) -> plt.Figure:
    """Validation Precision, Recall, and F1 vs. decision threshold (read-only explorer)."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=160)
    _apply_base_style(ax, fig)

    t = sweep_df["threshold"].to_numpy(dtype=float)
    ax.plot(
        t,
        sweep_df["precision"],
        color=CHART_TOKENS["primary"],
        linewidth=2.0,
        label="Precision",
    )
    ax.plot(
        t, sweep_df["recall"], color=CHART_TOKENS["secondary"], linewidth=2.0, label="Recall (TPR)"
    )
    ax.plot(t, sweep_df["f1"], color=CHART_TOKENS["low"], linewidth=2.2, label="F1-score")

    ax.axvline(
        frozen_threshold,
        color=CHART_TOKENS["ink"],
        linestyle="--",
        linewidth=1.5,
        label=f"Frozen t* = {frozen_threshold:.2f}",
    )
    if abs(inspect_threshold - frozen_threshold) >= 0.005:
        ax.axvline(
            inspect_threshold,
            color=CHART_TOKENS["caution"],
            linestyle=":",
            linewidth=1.8,
            label=f"Inspect t = {inspect_threshold:.2f}",
        )

    ax.set_xlim(float(t.min()), float(t.max()))
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Classification threshold (t)", fontsize=8.6, color=CHART_TOKENS["ink_secondary"])
    ax.set_ylabel("Validation score", fontsize=8.6, color=CHART_TOKENS["ink_secondary"])
    ax.set_title(
        "Precision, recall, and F1 trade-off across thresholds (validation set, n = 4,500)",
        fontsize=9.6,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=10,
    )
    ax.grid(True, color=CHART_TOKENS["grid"], linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=5,
        frameon=False,
        fontsize=8.0,
    )
    fig.tight_layout(pad=1.0)
    return fig


def render_model_comparison_figure(comp_df: pd.DataFrame) -> plt.Figure:
    """Dumbbell comparison of baseline vs. optimized validation PR-AUC and ROC-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True, dpi=160)
    fig.patch.set_facecolor(CHART_TOKENS["bg"])
    labels = comp_df["pair_label"].tolist()[::-1]
    y = np.arange(len(labels))

    specs = (
        (axes[0], "baseline_roc_auc", "optimized_roc_auc", "ROC-AUC (validation)", (0.72, 0.80)),
        (axes[1], "baseline_pr_auc", "optimized_pr_auc", "PR-AUC (validation)", (0.48, 0.58)),
    )
    for ax, base_col, opt_col, title, xlim in specs:
        _apply_base_style(ax, fig)
        b_vals = comp_df[base_col].to_numpy(dtype=float)[::-1]
        o_vals = comp_df[opt_col].to_numpy(dtype=float)[::-1]
        for yi, bv, ov in zip(y, b_vals, o_vals, strict=True):
            ax.plot([bv, ov], [yi, yi], color=CHART_TOKENS["axis"], linewidth=2.0, zorder=2)
        ax.scatter(
            b_vals,
            y,
            s=52,
            color=CHART_TOKENS["muted_bar"],
            edgecolor="white",
            linewidth=1.0,
            label="Baseline (Phase 05)",
            zorder=3,
        )
        ax.scatter(
            o_vals,
            y,
            s=62,
            color=CHART_TOKENS["primary"],
            edgecolor="white",
            linewidth=1.0,
            label="Optimized (Phase 06)",
            zorder=4,
        )
        for yi, ov in zip(y, o_vals, strict=True):
            ax.text(
                ov + 0.0022,
                yi,
                f"{ov:.4f}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=CHART_TOKENS["ink"],
            )
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=CHART_TOKENS["ink"], loc="left")
        ax.grid(axis="x", color=CHART_TOKENS["grid"], linewidth=0.7)
        ax.spines["left"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.3, color=CHART_TOKENS["ink"])
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8.2,
        bbox_to_anchor=(0.55, -0.02),
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0), pad=1.0)
    return fig


def render_feature_importance_figure(fi_df: pd.DataFrame, *, top_n: int = 12) -> plt.Figure:
    """Horizontal bar+SD whisker chart for individual permutation PR-AUC drop."""
    sub = fi_df.head(top_n).iloc[::-1]
    labels = [FEATURE_DISPLAY_NAMES.get(str(f), str(f)) for f in sub["feature"]]
    means = sub["perm_pr_auc_mean"].to_numpy(dtype=float)
    stds = sub["perm_pr_auc_std"].to_numpy(dtype=float)
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.0, 4.35), dpi=160)
    _apply_base_style(ax, fig)

    colors = [
        CHART_TOKENS["primary"] if i >= len(labels) - 5 else CHART_TOKENS["secondary"]
        for i in range(len(labels))
    ]
    bars = ax.barh(y, means, height=0.62, color=colors, edgecolor="none", alpha=0.92)
    ax.errorbar(
        means,
        y,
        xerr=stds,
        fmt="none",
        ecolor=CHART_TOKENS["ink_secondary"],
        elinewidth=1.0,
        capsize=2.5,
    )
    xmax = max(float(np.max(means + stds)), 0.01) * 1.24
    ax.set_xlim(0.0, xmax)
    for bar, m, s in zip(bars, means, stds, strict=True):
        ax.text(
            m + s + xmax * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.4f}",
            va="center",
            ha="left",
            fontsize=7.7,
            color=CHART_TOKENS["ink_secondary"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color=CHART_TOKENS["ink"])
    ax.set_xlabel(
        "Mean PR-AUC drop when feature is permuted (10 repeats, ±1 SD)",
        fontsize=8.4,
        color=CHART_TOKENS["ink_muted"],
    )
    ax.set_title(
        f"Top {top_n} individual features (validation set, n = 4,500)",
        fontsize=9.5,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="x", color=CHART_TOKENS["grid"], linewidth=0.7)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=1.0)
    return fig


def render_grouped_importance_figure(grp_df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar+SD whisker chart for joint permutation across 8 feature families."""
    sub = grp_df.sort_values("pr_auc_drop_mean", ascending=True)
    labels = [
        f"{FAMILY_DISPLAY_NAMES.get(str(g), str(g))} ({int(n)})"
        for g, n in zip(sub["feature_group"], sub["n_features"], strict=True)
    ]
    means = sub["pr_auc_drop_mean"].to_numpy(dtype=float)
    stds = sub["pr_auc_drop_std"].to_numpy(dtype=float)
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=160)
    _apply_base_style(ax, fig)

    colors = [CHART_TOKENS["primary"] if m >= 0.05 else CHART_TOKENS["secondary"] for m in means]
    bars = ax.barh(y, means, height=0.6, color=colors, edgecolor="none", alpha=0.92)
    ax.errorbar(
        means,
        y,
        xerr=stds,
        fmt="none",
        ecolor=CHART_TOKENS["ink_secondary"],
        elinewidth=1.0,
        capsize=2.5,
    )
    ax.axvline(0.0, color=CHART_TOKENS["ink"], linewidth=0.9)
    xmin = min(0.0, float(np.min(means - stds)) * 1.35)
    xmax = max(float(np.max(means + stds)), 0.02) * 1.2
    ax.set_xlim(xmin, xmax)
    for bar, m, s in zip(bars, means, stds, strict=True):
        x_pos = (m + s + xmax * 0.015) if m >= 0 else xmax * 0.015
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.4f}",
            va="center",
            ha="left",
            fontsize=7.8,
            color=CHART_TOKENS["ink_secondary"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color=CHART_TOKENS["ink"])
    ax.set_xlabel(
        "Mean PR-AUC drop when feature family is permuted jointly (10 repeats, ±1 SD)",
        fontsize=8.4,
        color=CHART_TOKENS["ink_muted"],
    )
    ax.set_title(
        "Grouped permutation importance across correlated feature families",
        fontsize=9.5,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="x", color=CHART_TOKENS["grid"], linewidth=0.7)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=1.0)
    return fig


def render_fairness_group_figure(
    df_attr: pd.DataFrame,
    attribute_label: str,
) -> plt.Figure:
    """Two-panel subgroup chart: Observed vs. Predicted Rate, and FPR vs. Recall (95% CI)."""
    rows = df_attr.loc[~df_attr["absent_in_split"]].copy()
    groups = [
        f"{g} (n={int(n)})" + (" *" if bool(sm) else "")
        for g, n, sm in zip(rows["group"], rows["n"], rows["small_sample_flag"], strict=True)
    ]
    x = np.arange(len(groups))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=160)
    fig.patch.set_facecolor(CHART_TOKENS["bg"])

    # Panel 1: Observed vs. Predicted default rate
    ax1 = axes[0]
    _apply_base_style(ax1, fig)
    obs = rows["default_prevalence"].to_numpy(dtype=float) * 100.0
    pred = rows["predicted_default_rate"].to_numpy(dtype=float) * 100.0
    obs_err = np.vstack(
        [
            np.maximum(0.0, obs - rows["prev_ci_low"].to_numpy(dtype=float) * 100.0),
            np.maximum(0.0, rows["prev_ci_high"].to_numpy(dtype=float) * 100.0 - obs),
        ]
    )
    pred_err = np.vstack(
        [
            np.maximum(0.0, pred - rows["ppr_ci_low"].to_numpy(dtype=float) * 100.0),
            np.maximum(0.0, rows["ppr_ci_high"].to_numpy(dtype=float) * 100.0 - pred),
        ]
    )
    ax1.bar(
        x - w / 2,
        obs,
        width=w,
        color=CHART_TOKENS["muted_bar"],
        label="Observed default rate",
        yerr=obs_err,
        error_kw={"ecolor": CHART_TOKENS["ink_secondary"], "lw": 0.9, "capsize": 2.2},
    )
    ax1.bar(
        x + w / 2,
        pred,
        width=w,
        color=CHART_TOKENS["primary"],
        label="Predicted flag rate (t*=0.29)",
        yerr=pred_err,
        error_kw={"ecolor": CHART_TOKENS["ink"], "lw": 0.9, "capsize": 2.2},
    )
    max_p1 = max(
        float(np.max(rows["prev_ci_high"].to_numpy(dtype=float) * 100.0)),
        float(np.max(rows["ppr_ci_high"].to_numpy(dtype=float) * 100.0)),
        20.0,
    )
    ax1.set_ylim(0.0, min(105.0, max_p1 * 1.18))
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, rotation=24, ha="right", fontsize=7.4)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title(
        f"{attribute_label}: observed vs. predicted rate",
        fontsize=9.1,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=22,
    )
    ax1.grid(axis="y", color=CHART_TOKENS["grid"], linewidth=0.7)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.1,
        handlelength=1.2,
    )

    # Panel 2: FPR vs. Recall (TPR) with Wilson 95% CIs
    ax2 = axes[1]
    _apply_base_style(ax2, fig)
    fpr = rows["fpr"].fillna(0.0).to_numpy(dtype=float) * 100.0
    tpr = rows["recall_tpr"].fillna(0.0).to_numpy(dtype=float) * 100.0
    fpr_low = rows["fpr_ci_low"].fillna(0.0).to_numpy(dtype=float) * 100.0
    fpr_high = rows["fpr_ci_high"].fillna(0.0).to_numpy(dtype=float) * 100.0
    tpr_low = rows["tpr_ci_low"].fillna(0.0).to_numpy(dtype=float) * 100.0
    tpr_high = rows["tpr_ci_high"].fillna(0.0).to_numpy(dtype=float) * 100.0

    ax2.bar(
        x - w / 2,
        fpr,
        width=w,
        color=CHART_TOKENS["high"],
        alpha=0.88,
        label="False positive rate (FPR)",
        yerr=np.vstack([np.maximum(0.0, fpr - fpr_low), np.maximum(0.0, fpr_high - fpr)]),
        error_kw={"ecolor": CHART_TOKENS["ink_secondary"], "lw": 0.9, "capsize": 2.2},
    )
    ax2.bar(
        x + w / 2,
        tpr,
        width=w,
        color=CHART_TOKENS["secondary"],
        alpha=0.92,
        label="Recall / true positive rate (TPR)",
        yerr=np.vstack([np.maximum(0.0, tpr - tpr_low), np.maximum(0.0, tpr_high - tpr)]),
        error_kw={"ecolor": CHART_TOKENS["ink_secondary"], "lw": 0.9, "capsize": 2.2},
    )
    max_p2 = max(
        float(np.max(fpr_high)),
        float(np.max(tpr_high)),
        20.0,
    )
    ax2.set_ylim(0.0, min(105.0, max_p2 * 1.14))
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, rotation=24, ha="right", fontsize=7.4)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_title(
        f"{attribute_label}: error rates (95% Wilson CI)",
        fontsize=9.1,
        fontweight="bold",
        color=CHART_TOKENS["ink"],
        loc="left",
        pad=22,
    )
    ax2.grid(axis="y", color=CHART_TOKENS["grid"], linewidth=0.7)
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.1,
        handlelength=1.2,
    )

    fig.tight_layout(pad=1.2, rect=(0.0, 0.03, 1.0, 0.96))
    return fig
