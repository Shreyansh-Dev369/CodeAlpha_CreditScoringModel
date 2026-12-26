"""High-resolution, publication-quality Matplotlib & Seaborn charts for Phase 03 EDA.

All figures are generated from the actual loaded DataFrame and organized under
``reports/figures/phase_03/{target,univariate,bivariate,multivariate,outliers,fairness}/``.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any

# Redirect matplotlib config cache to project .tmp so C: drive stays free.
_TMP_MPL = Path(__file__).resolve().parents[2] / ".tmp" / "mpl"
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_MPL))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import DATASET_DOI, DATASET_LICENSE, TARGET_COLUMN  # noqa: E402
from src.eda.analysis import (  # noqa: E402
    AGE_BIN_EDGES,
    AGE_BIN_LABELS,
    CHRONO_BILL_COLUMNS,
    CHRONO_MONTH_LABELS,
    CHRONO_PAY_AMT_COLUMNS,
    CHRONO_PAY_STATUS_COLUMNS,
    EDUCATION_LABELS,
    LIMIT_BAL_BINS,
    LIMIT_BAL_LABELS,
    MARRIAGE_LABELS,
    SEX_LABELS,
    wilson_ci,
)

# Colorblind-friendly editorial palette
COLOR_NON_DEFAULT = "#1F5A8A"
COLOR_DEFAULT = "#C0392B"
COLOR_NEUTRAL = "#2A7B76"
COLOR_SLATE = "#4A5568"
COLOR_AUDIT = "#9A6700"
COLOR_LIGHT_GRID = "#CBD5E0"
SOURCE_CAPTION = (
    f"Source: UCI Default of Credit Card Clients (ID: 350, Taiwan, Apr-Sep 2005) | "
    f"DOI: {DATASET_DOI} | {DATASET_LICENSE}"
)
SAVE_DPI = 180


def configure_plot_style() -> None:
    """Apply consistent typography, grid, and spine styling across all EDA figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.edgecolor": "#A0AEC0",
            "axes.linewidth": 0.8,
            "grid.color": COLOR_LIGHT_GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _signed_log1p(values: pd.Series | np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr = np.asarray(values, dtype=float)
    return np.asarray(np.sign(arr) * np.log1p(np.abs(arr)), dtype=float)


def _finish_figure(fig: plt.Figure, output_path: Path, caption: str = SOURCE_CAPTION) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    max_chars = max(72, int(fig.get_figwidth() * 14.5))
    wrapped = textwrap.fill(caption, width=max_chars)
    line_count = wrapped.count("\n") + 1
    bottom_pad = 0.04 if line_count == 1 else 0.068
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6, color="#4A5568")
    fig.tight_layout(rect=(0.0, bottom_pad, 1.0, 0.965))
    fig.savefig(output_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return output_path


def _fmt_nt_thousands(x: float, _pos: int | None = None) -> str:
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}k"
    return f"{x:.0f}"


def _plot_target_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    vc = df[TARGET_COLUMN].value_counts().sort_index()
    c0, c1 = int(vc.get(0, 0)), int(vc.get(1, 0))
    total = c0 + c1
    p0, p1 = (c0 / total) * 100.0, (c1 / total) * 100.0
    labels = ["0: No Default\nNext Month", "1: Default\nNext Month"]

    # 1. Target class counts
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(
        labels,
        [c0, c1],
        color=[COLOR_NON_DEFAULT, COLOR_DEFAULT],
        width=0.52,
        edgecolor="#1A202C",
        linewidth=0.7,
    )
    for bar, cnt in zip(bars, [c0, c1], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + total * 0.018,
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1A202C",
        )
    ax.set_title("Target Variable Class Counts (Next-Month Default)")
    ax.set_ylabel("Number of Credit Card Accounts")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(0, max(c0, c1) * 1.18)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    paths.append(
        _finish_figure(
            fig,
            out_dir / "target" / "target_class_counts.png",
            f"n = {total:,} | Non-default : Default ratio = {c0 / c1:.2f} : 1 | {SOURCE_CAPTION}",
        )
    )

    # 2. Target class percentages (horizontal 100% composition + majority baseline note)
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.barh(
        ["Portfolio\n(n = 30,000)"],
        [p0],
        color=COLOR_NON_DEFAULT,
        height=0.48,
        label=f"0: No Default ({p0:.2f}%)",
    )
    ax.barh(
        ["Portfolio\n(n = 30,000)"],
        [p1],
        left=[p0],
        color=COLOR_DEFAULT,
        height=0.48,
        label=f"1: Default ({p1:.2f}%)",
    )
    ax.text(
        p0 / 2.0,
        0,
        f"{p0:.2f}%\n({c0:,})",
        ha="center",
        va="center",
        color="white",
        fontsize=11,
        fontweight="bold",
    )
    ax.text(
        p0 + p1 / 2.0,
        0,
        f"{p1:.2f}%\n({c1:,})",
        ha="center",
        va="center",
        color="white",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of Accounts (%)")
    ax.set_title("Target Class Composition & Majority-Class Baseline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)
    paths.append(
        _finish_figure(
            fig,
            out_dir / "target" / "target_class_percentages.png",
            (
                f"Always-predict-0 baseline accuracy = {p0:.2f}% (0% default recall) | "
                f"{SOURCE_CAPTION}"
            ),
        )
    )
    return paths


def _plot_univariate_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    uni_dir = out_dir / "univariate"

    # 3. LIMIT_BAL distribution (histogram + KDE + boxplot)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8.6, 5.8), gridspec_kw={"height_ratios": [3.2, 1.1]}, sharex=True
    )
    vals = df["LIMIT_BAL"] / 1_000.0
    sns.histplot(
        vals,
        bins=40,
        kde=True,
        color=COLOR_NEUTRAL,
        alpha=0.62,
        edgecolor="white",
        linewidth=0.4,
        ax=ax_top,
    )
    med = float(vals.median())
    mean = float(vals.mean())
    ax_top.axvline(
        med, color=COLOR_DEFAULT, linestyle="--", linewidth=1.6, label=f"Median: {med:,.0f}k NT$"
    )
    ax_top.axvline(
        mean, color=COLOR_NON_DEFAULT, linestyle=":", linewidth=1.8, label=f"Mean: {mean:,.0f}k NT$"
    )
    ax_top.set_title(
        f"Credit Limit (LIMIT_BAL) Distribution  [Skewness = {df['LIMIT_BAL'].skew():.2f}]"
    )
    ax_top.set_ylabel("Number of Accounts")
    ax_top.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax_top.legend(frameon=True, facecolor="white", framealpha=0.9)
    sns.despine(ax=ax_top)

    sns.boxplot(x=vals, color="#90CDF4", fliersize=2.5, width=0.5, ax=ax_bot)
    ax_bot.set_xlabel("Credit Limit — LIMIT_BAL (Thousand NT$)")
    ax_bot.set_yticks([])
    ax_bot.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    sns.despine(ax=ax_bot, left=True)
    paths.append(_finish_figure(fig, uni_dir / "limit_bal_distribution.png"))

    # 4. AGE distribution (audit-only demographic)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8.4, 5.6), gridspec_kw={"height_ratios": [3.2, 1.1]}, sharex=True
    )
    sns.histplot(
        df["AGE"],
        bins=range(20, 82, 2),
        kde=True,
        color=COLOR_AUDIT,
        alpha=0.55,
        edgecolor="white",
        ax=ax_top,
    )
    ax_top.axvline(
        df["AGE"].median(),
        color=COLOR_DEFAULT,
        linestyle="--",
        linewidth=1.6,
        label=f"Median: {df['AGE'].median():.0f} yrs",
    )
    ax_top.axvline(
        df["AGE"].mean(),
        color=COLOR_NON_DEFAULT,
        linestyle=":",
        linewidth=1.8,
        label=f"Mean: {df['AGE'].mean():.1f} yrs",
    )
    ax_top.set_title(f"AGE Distribution — Fairness-Audit Only [Skewness = {df['AGE'].skew():.2f}]")
    ax_top.set_ylabel("Number of Accounts")
    ax_top.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax_top.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax_top)

    sns.boxplot(x=df["AGE"], color="#F6E05E", fliersize=2.5, width=0.5, ax=ax_bot)
    ax_bot.set_xlabel("Client Age (Years) — Excluded from Primary Predictive Model")
    ax_bot.set_yticks([])
    sns.despine(ax=ax_bot, left=True)
    paths.append(_finish_figure(fig, uni_dir / "age_distribution_audit.png"))

    # 5. BILL_AMT signed-log1p 6-month panel (chronological Apr -> Sep 2005)
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharex=True, sharey=True)
    for ax, col, month in zip(axes.ravel(), CHRONO_BILL_COLUMNS, CHRONO_MONTH_LABELS, strict=True):
        s_log = _signed_log1p(df[col])
        sns.histplot(s_log, bins=45, color=COLOR_NON_DEFAULT, alpha=0.7, edgecolor="none", ax=ax)
        neg_pct = float((df[col] < 0).mean() * 100.0)
        zero_pct = float((df[col] == 0).mean() * 100.0)
        ax.set_title(f"{col} ({month})", fontsize=10.5)
        ax.text(
            0.03,
            0.93,
            f"Neg: {neg_pct:.1f}% | Zero: {zero_pct:.1f}%\nMed: {df[col].median():,.0f} NT$",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "#CBD5E0",
            },
        )
        ax.set_xlabel("sign(x) * log1p(|x|) [viz only]")
        ax.set_ylabel("Accounts")
        sns.despine(ax=ax)
    fig.suptitle(
        "Bill Statement Distributions — Signed-Log Scale (Apr to Sep 2005)",
        fontsize=13,
        fontweight="bold",
    )
    paths.append(
        _finish_figure(
            fig,
            uni_dir / "bill_amt_distributions_signed_log.png",
            (
                "Display transform only (raw values unmodified) | ~10 = NT$22k, ~12 = NT$163k | "
                f"{SOURCE_CAPTION}"
            ),
        )
    )

    # 6. PAY_AMT log1p (positive payments) + zero-payment share annotated
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharex=True, sharey=True)
    for ax, col, month in zip(
        axes.ravel(), CHRONO_PAY_AMT_COLUMNS, CHRONO_MONTH_LABELS, strict=True
    ):
        pos = df.loc[df[col] > 0, col]
        sns.histplot(
            np.log1p(pos), bins=40, color=COLOR_NEUTRAL, alpha=0.75, edgecolor="none", ax=ax
        )
        zero_pct = float((df[col] == 0).mean() * 100.0)
        ax.set_title(f"{col} ({month})", fontsize=10.5)
        ax.text(
            0.03,
            0.93,
            (
                f"Zero pay: {zero_pct:.1f}%\n"
                f"Med (all): {df[col].median():,.0f} NT$\n"
                f"Med (>0): {pos.median():,.0f} NT$"
            ),
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "#CBD5E0",
            },
        )
        ax.set_xlabel("log1p(PAY_AMT) for PAY_AMT > 0")
        ax.set_ylabel("Accounts")
        sns.despine(ax=ax)
    fig.suptitle(
        "Positive Previous-Payment Distributions — Log1p Scale (Apr to Sep 2005)",
        fontsize=13,
        fontweight="bold",
    )
    paths.append(
        _finish_figure(
            fig,
            uni_dir / "pay_amt_distributions_log.png",
            f"Zero-payment accounts annotated per panel; display transform only | {SOURCE_CAPTION}",
        )
    )

    # 7. PAY_* status code percentage distributions (chronological)
    all_codes = sorted({int(v) for col in CHRONO_PAY_STATUS_COLUMNS for v in df[col].unique()})
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.0), sharex=True, sharey=True)
    for ax, col, month in zip(
        axes.ravel(), CHRONO_PAY_STATUS_COLUMNS, CHRONO_MONTH_LABELS, strict=True
    ):
        pct = df[col].value_counts(normalize=True).reindex(all_codes, fill_value=0.0) * 100.0
        bar_colors = [
            COLOR_AUDIT if c in (-2, 0) else (COLOR_NON_DEFAULT if c == -1 else COLOR_DEFAULT)
            for c in all_codes
        ]
        ax.bar(
            [str(c) for c in all_codes],
            pct.values,
            color=bar_colors,
            edgecolor="#1A202C",
            linewidth=0.4,
        )
        ax.set_title(f"{col} ({month})", fontsize=10.5)
        ax.set_xlabel("Repayment Status Code")
        ax.set_ylabel("% of Accounts")
        ax.set_ylim(0, 65)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=COLOR_AUDIT, edgecolor="#1A202C", label="-2, 0: Omitted from UCI summary"),
        Patch(
            facecolor=COLOR_NON_DEFAULT, edgecolor="#1A202C", label="-1: Pay duly (official UCI)"
        ),
        Patch(
            facecolor=COLOR_DEFAULT, edgecolor="#1A202C", label="1-8: Months delayed (official UCI)"
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "Repayment Status Distributions Across Six Months (Apr to Sep 2005)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.90))
    fig.text(
        0.5,
        0.01,
        f"Code 9 does not appear in dataset; code 1 absent in PAY_5 & PAY_6 | {SOURCE_CAPTION}",
        ha="center",
        fontsize=7.6,
        color="#4A5568",
    )
    uni_dir.mkdir(parents=True, exist_ok=True)
    out_pay = uni_dir / "pay_status_distributions.png"
    fig.savefig(out_pay, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    paths.append(out_pay)

    # 8. Demographics distributions (audit only)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    demo_specs = [
        ("SEX", SEX_LABELS, "SEX (Audit-Only)"),
        ("EDUCATION", EDUCATION_LABELS, "EDUCATION (Audit-Only)"),
        ("MARRIAGE", MARRIAGE_LABELS, "MARRIAGE (Audit-Only)"),
    ]
    for ax, (col, lmap, title) in zip(axes, demo_specs, strict=True):
        vc = df[col].value_counts().sort_index()
        x_labels = [lmap.get(int(k), str(k)) for k in vc.index]
        pcts = (vc.values / len(df)) * 100.0
        bars = ax.bar(
            x_labels, pcts, color=COLOR_AUDIT, alpha=0.82, edgecolor="#1A202C", linewidth=0.5
        )
        for bar, cnt, pct in zip(bars, vc.values, pcts, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                pct + 1.0,
                f"{pct:.1f}%\n({cnt:,})",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("% of Accounts")
        ax.set_ylim(0, max(pcts) * 1.24)
        ax.tick_params(axis="x", rotation=28)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
    fig.suptitle(
        "Categorical Demographic Distributions — Reserved for Fairness Audit Only",
        fontsize=12.5,
        fontweight="bold",
    )
    paths.append(_finish_figure(fig, uni_dir / "demographics_distributions_audit.png"))
    return paths


def _plot_bivariate_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    bi_dir = out_dir / "bivariate"
    base_rate = float(df[TARGET_COLUMN].mean() * 100.0)

    # 9. LIMIT_BAL vs default (boxplot + default rate by band)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    plot_df = df.assign(
        target_label=df[TARGET_COLUMN].map({0: "0: No Default", 1: "1: Default"}),
        limit_k=df["LIMIT_BAL"] / 1_000.0,
    )
    sns.boxplot(
        data=plot_df,
        x="target_label",
        y="limit_k",
        order=["0: No Default", "1: Default"],
        hue="target_label",
        hue_order=["0: No Default", "1: Default"],
        palette={"0: No Default": COLOR_NON_DEFAULT, "1: Default": COLOR_DEFAULT},
        legend=False,
        fliersize=2.0,
        ax=ax1,
    )
    ax1.set_title("Credit Limit Distribution by Default Outcome")
    ax1.set_xlabel("")
    ax1.set_ylabel("LIMIT_BAL (Thousand NT$)")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for i, cls in enumerate((0, 1)):
        med = float(df.loc[df[TARGET_COLUMN] == cls, "LIMIT_BAL"].median() / 1_000.0)
        ax1.text(
            i,
            med + 18,
            f"Median:\n{med:,.0f}k",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1A202C",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "none",
            },
        )
    sns.despine(ax=ax1)

    bands = pd.cut(
        df["LIMIT_BAL"], bins=list(LIMIT_BAL_BINS), labels=list(LIMIT_BAL_LABELS), right=True
    )
    band_stats = (
        df.assign(band=bands).groupby("band", observed=True)[TARGET_COLUMN].agg(["count", "sum"])
    )
    rates = (band_stats["sum"] / band_stats["count"]) * 100.0
    bars = ax2.bar(
        band_stats.index.astype(str),
        rates.values,
        color=COLOR_NEUTRAL,
        edgecolor="#1A202C",
        linewidth=0.5,
    )
    ax2.axhline(
        base_rate,
        color=COLOR_DEFAULT,
        linestyle="--",
        linewidth=1.4,
        label=f"Overall rate: {base_rate:.2f}%",
    )
    for bar, cnt, rt in zip(bars, band_stats["count"].values, rates.values, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            rt + 0.8,
            f"{rt:.1f}%\n(n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_title("Observed Default Rate by Credit-Limit Band (NT$)")
    ax2.set_xlabel("LIMIT_BAL Band")
    ax2.set_ylabel("Default Rate (%)")
    ax2.set_ylim(0, max(rates.values) * 1.25)
    ax2.tick_params(axis="x", rotation=22)
    ax2.legend(frameon=True, facecolor="white")
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2)
    paths.append(_finish_figure(fig, bi_dir / "limit_bal_vs_default.png"))

    # 10. PAY_* status vs default (heatmap across months + PAY_0 bar chart)
    all_codes = sorted({int(v) for col in CHRONO_PAY_STATUS_COLUMNS for v in df[col].unique()})
    rate_mat = pd.DataFrame(index=all_codes, columns=list(CHRONO_MONTH_LABELS), dtype=float)
    annot_mat = pd.DataFrame(index=all_codes, columns=list(CHRONO_MONTH_LABELS), dtype=object)
    for col, month in zip(CHRONO_PAY_STATUS_COLUMNS, CHRONO_MONTH_LABELS, strict=True):
        grp = df.groupby(col)[TARGET_COLUMN].agg(["count", "mean"])
        for code in all_codes:
            if code in grp.index:
                cnt = int(grp.loc[code, "count"])
                rt = float(grp.loc[code, "mean"] * 100.0)
                rate_mat.loc[code, month] = rt
                annot_mat.loc[code, month] = f"{rt:.0f}%*" if cnt < 50 else f"{rt:.1f}%"
            else:
                rate_mat.loc[code, month] = np.nan
                annot_mat.loc[code, month] = "—"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    sns.heatmap(
        rate_mat,
        annot=annot_mat,
        fmt="",
        cmap="YlOrRd",
        vmin=0,
        vmax=85,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Observed Default Rate (%)"},
        ax=ax1,
    )
    ax1.set_title("Default Rate (%) by Repayment Status & Month")
    ax1.set_xlabel("Month (Oldest → Newest)")
    ax1.set_ylabel("Repayment Status Code")
    ax1.tick_params(axis="x", rotation=20)

    p0 = df.groupby("PAY_0")[TARGET_COLUMN].agg(["count", "sum"])
    p0_rates = (p0["sum"] / p0["count"]) * 100.0
    p0_ci = [wilson_ci(int(s), int(n)) for s, n in zip(p0["sum"], p0["count"], strict=True)]
    err_low = [max(0.0, r - lo * 100.0) for r, (lo, _) in zip(p0_rates, p0_ci, strict=True)]
    err_high = [max(0.0, hi * 100.0 - r) for r, (_, hi) in zip(p0_rates, p0_ci, strict=True)]
    bar_colors = [
        COLOR_AUDIT if c in (-2, 0) else (COLOR_NON_DEFAULT if c == -1 else COLOR_DEFAULT)
        for c in p0.index
    ]
    ax2.bar(
        [str(int(c)) for c in p0.index],
        p0_rates.values,
        yerr=[err_low, err_high],
        capsize=3,
        color=bar_colors,
        edgecolor="#1A202C",
        linewidth=0.5,
    )
    ax2.axhline(
        base_rate,
        color=COLOR_SLATE,
        linestyle="--",
        linewidth=1.3,
        label=f"Overall: {base_rate:.2f}%",
    )
    ax2.set_title("PAY_0 (Sep 2005) Default Rate with 95% Wilson CI")
    ax2.set_xlabel("PAY_0 Code (note non-monotonic -2 / -1 / 0)")
    ax2.set_ylabel("Default Rate (%)")
    ax2.set_ylim(0, 102)
    ax2.legend(loc="upper left", frameon=True, facecolor="white")
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2)
    paths.append(
        _finish_figure(
            fig,
            bi_dir / "pay_status_vs_default.png",
            (
                "*Cells with n < 50 accounts (high sampling uncertainty); "
                f"descriptive association only | {SOURCE_CAPTION}"
            ),
        )
    )

    # 11. Repeated delayed-payment counts vs default
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    for ax, thr, title in (
        (ax1, 1, "Months with Any Delay (PAY_t >= 1)"),
        (ax2, 2, "Months with Severe Delay (PAY_t >= 2)"),
    ):
        cnt_series = df.loc[:, list(CHRONO_PAY_STATUS_COLUMNS)].ge(thr).sum(axis=1)
        grp = df.assign(k=cnt_series).groupby("k")[TARGET_COLUMN].agg(["count", "sum"])
        rates = (grp["sum"] / grp["count"]) * 100.0
        bars = ax.bar(
            grp.index.astype(str),
            rates.values,
            color=COLOR_DEFAULT if thr == 2 else COLOR_NON_DEFAULT,
            alpha=0.88,
            edgecolor="#1A202C",
            linewidth=0.5,
        )
        ax.axhline(
            base_rate,
            color=COLOR_SLATE,
            linestyle="--",
            linewidth=1.3,
            label=f"Overall: {base_rate:.2f}%",
        )
        for bar, n, rt in zip(bars, grp["count"].values, rates.values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                rt + 1.5,
                f"{rt:.1f}%\n(n={n:,})",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )
        ax.set_title(title)
        ax.set_xlabel("Number of Months (out of 6)")
        ax.set_ylabel("Default Rate (%)")
        ax.set_ylim(0, 96)
        ax.legend(loc="upper left", frameon=True, facecolor="white")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
    fig.suptitle(
        "Observed Default Rate vs. Count of Delayed Repayment Months",
        fontsize=12.5,
        fontweight="bold",
    )
    paths.append(_finish_figure(fig, bi_dir / "delayed_months_vs_default.png"))

    # 12. BILL_AMT vs default (monthly median + IQR band & BILL_AMT1 signed-log overlay)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x = np.arange(len(CHRONO_MONTH_LABELS))
    for cls, color, label in (
        (0, COLOR_NON_DEFAULT, "0: No Default"),
        (1, COLOR_DEFAULT, "1: Default"),
    ):
        sub = df.loc[df[TARGET_COLUMN] == cls]
        meds = [float(sub[c].median()) for c in CHRONO_BILL_COLUMNS]
        q25s = [float(sub[c].quantile(0.25)) for c in CHRONO_BILL_COLUMNS]
        q75s = [float(sub[c].quantile(0.75)) for c in CHRONO_BILL_COLUMNS]
        ax1.plot(x, meds, marker="o", linewidth=2.0, color=color, label=f"{label} (median)")
        ax1.fill_between(x, q25s, q75s, color=color, alpha=0.14, label=f"{label} (IQR)")
    ax1.set_xticks(x, list(CHRONO_MONTH_LABELS), rotation=20)
    ax1.set_title("Bill Statement Median & IQR by Default Outcome")
    ax1.set_ylabel("BILL_AMT (NT$)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_nt_thousands))
    ax1.legend(fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    for cls, color, label in (
        (0, COLOR_NON_DEFAULT, "0: No Default"),
        (1, COLOR_DEFAULT, "1: Default"),
    ):
        sns.kdeplot(
            _signed_log1p(df.loc[df[TARGET_COLUMN] == cls, "BILL_AMT1"]),
            color=color,
            fill=True,
            alpha=0.25,
            linewidth=1.8,
            label=label,
            ax=ax2,
        )
    ax2.set_title("BILL_AMT1 (Sep 2005) Signed-Log Density by Outcome")
    ax2.set_xlabel("sign(x) * log1p(|x|) [viz only]")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax2)
    paths.append(_finish_figure(fig, bi_dir / "bill_amt_vs_default.png"))

    # 13. PAY_AMT vs default (monthly median + zero-payment % by outcome)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    for cls, color, label in (
        (0, COLOR_NON_DEFAULT, "0: No Default"),
        (1, COLOR_DEFAULT, "1: Default"),
    ):
        sub = df.loc[df[TARGET_COLUMN] == cls]
        meds = [float(sub[c].median()) for c in CHRONO_PAY_AMT_COLUMNS]
        zeros = [float((sub[c] == 0).mean() * 100.0) for c in CHRONO_PAY_AMT_COLUMNS]
        ax1.plot(x, meds, marker="o", linewidth=2.0, color=color, label=label)
        ax2.plot(x, zeros, marker="s", linewidth=2.0, color=color, label=label)
    ax1.set_xticks(x, list(CHRONO_MONTH_LABELS), rotation=20)
    ax1.set_title("Median Monthly Payment Amount by Outcome")
    ax1.set_ylabel("Median PAY_AMT (NT$)")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    ax2.set_xticks(x, list(CHRONO_MONTH_LABELS), rotation=20)
    ax2.set_title("Zero-Payment Account Share (%) by Outcome")
    ax2.set_ylabel("Accounts with PAY_AMT == 0 (%)")
    ax2.set_ylim(0, 42)
    ax2.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax2)
    paths.append(_finish_figure(fig, bi_dir / "pay_amt_vs_default.png"))
    return paths


def _plot_multivariate_figures(
    df: pd.DataFrame,
    corr_results: dict[str, Any],
    monthly_df: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    paths: list[Path] = []
    mv_dir = out_dir / "multivariate"

    # 14. Pearson correlation heatmap (continuous financial vars)
    pearson = corr_results["pearson_continuous"]
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    sns.heatmap(
        pearson,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation — Continuous Financial Features (Chronological Order)")
    ax.tick_params(axis="x", rotation=40)
    ax.tick_params(axis="y", rotation=0)
    paths.append(
        _finish_figure(
            fig,
            mv_dir / "pearson_correlation_heatmap.png",
            (
                "Continuous monetary variables only (excludes ordinal PAY_* & demographics); "
                f"correlation != causation | {SOURCE_CAPTION}"
            ),
        )
    )

    # 15. Spearman correlation heatmap (continuous + ordinal PAY_* + target)
    spearman = corr_results["spearman_with_ordinal_and_target"]
    mask_s = np.triu(np.ones_like(spearman, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(12.2, 10.2))
    sns.heatmap(
        spearman,
        mask=mask_s,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.6},
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.78, "label": "Spearman rho"},
        ax=ax,
    )
    ax.set_title("Spearman Rank Correlation — Financial Features, PAY_* & Target")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    paths.append(
        _finish_figure(
            fig,
            mv_dir / "spearman_correlation_heatmap.png",
            (
                "Ordinal/monotonic summary only (PAY_* is non-monotonic at -2/-1/0); "
                f"excludes demographics | {SOURCE_CAPTION}"
            ),
        )
    )

    # 16. Monthly chronological trends (Apr -> Sep 2005)
    x = np.arange(len(monthly_df))
    labels = monthly_df["month"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))
    axes[0].plot(
        x,
        monthly_df["bill_median"],
        marker="o",
        color=COLOR_NON_DEFAULT,
        linewidth=2.0,
        label="Median Bill",
    )
    axes[0].plot(
        x,
        monthly_df["pay_amt_median"],
        marker="s",
        color=COLOR_NEUTRAL,
        linewidth=2.0,
        label="Median Payment",
    )
    axes[0].set_title("Median Bill & Payment (NT$)")
    axes[0].set_xticks(x, labels, rotation=25)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_nt_thousands))
    axes[0].legend(frameon=True, facecolor="white")
    sns.despine(ax=axes[0])

    axes[1].plot(
        x,
        monthly_df["status_ge1_pct"],
        marker="o",
        color=COLOR_DEFAULT,
        linewidth=2.0,
        label="Delayed (PAY >= 1)",
    )
    axes[1].plot(
        x,
        monthly_df["status_ge2_pct"],
        marker="^",
        color="#7B341E",
        linewidth=2.0,
        label="Severe (PAY >= 2)",
    )
    axes[1].plot(
        x,
        monthly_df["status_neg2_pct"],
        marker="s",
        color=COLOR_AUDIT,
        linewidth=1.8,
        linestyle="--",
        label="Code -2",
    )
    axes[1].set_title("Repayment Status Shares (%)")
    axes[1].set_xticks(x, labels, rotation=25)
    axes[1].set_ylabel("% of Accounts")
    axes[1].legend(fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=axes[1])

    axes[2].plot(
        x,
        monthly_df["pay_amt_zero_pct"],
        marker="o",
        color=COLOR_SLATE,
        linewidth=2.0,
        label="Zero Payment",
    )
    axes[2].plot(
        x,
        monthly_df["bill_zero_pct"],
        marker="s",
        color=COLOR_NEUTRAL,
        linewidth=1.8,
        label="Zero Bill",
    )
    axes[2].plot(
        x,
        monthly_df["over_limit_pct"],
        marker="^",
        color=COLOR_DEFAULT,
        linewidth=1.8,
        label="Over Limit",
    )
    axes[2].plot(
        x,
        monthly_df["bill_negative_pct"],
        marker="d",
        color=COLOR_AUDIT,
        linewidth=1.6,
        label="Negative Bill",
    )
    axes[2].set_title("Account Edge-Case Shares (%)")
    axes[2].set_xticks(x, labels, rotation=25)
    axes[2].set_ylabel("% of Accounts")
    axes[2].legend(fontsize=8, frameon=True, facecolor="white")
    sns.despine(ax=axes[2])

    fig.suptitle(
        "Chronological Portfolio Trends (Verified Order: Apr 2005 → Sep 2005)",
        fontsize=12.8,
        fontweight="bold",
    )
    paths.append(_finish_figure(fig, mv_dir / "monthly_chronological_trends.png"))

    # 17. Financial behavior relationships (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7))
    hb = axes[0].hexbin(
        df["LIMIT_BAL"] / 1_000.0,
        df["BILL_AMT1"] / 1_000.0,
        gridsize=36,
        bins="log",
        cmap="Blues",
        mincnt=1,
    )
    lim_line = np.linspace(0, 800, 100)
    axes[0].plot(
        lim_line,
        lim_line,
        color=COLOR_DEFAULT,
        linestyle="--",
        linewidth=1.4,
        label="BILL_AMT1 = LIMIT_BAL",
    )
    axes[0].set_xlim(0, 800)
    axes[0].set_ylim(-50, 700)
    axes[0].set_title("LIMIT_BAL vs. BILL_AMT1 (Sep 2005)")
    axes[0].set_xlabel("LIMIT_BAL (k NT$)")
    axes[0].set_ylabel("BILL_AMT1 (k NT$)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=True, facecolor="white")
    fig.colorbar(hb, ax=axes[0], label="log10(count)", shrink=0.82)

    valid_lag = (df["BILL_AMT2"] > 0) & (df["BILL_AMT2"] <= 500_000) & (df["PAY_AMT1"] <= 200_000)
    hb2 = axes[1].hexbin(
        df.loc[valid_lag, "BILL_AMT2"] / 1_000.0,
        df.loc[valid_lag, "PAY_AMT1"] / 1_000.0,
        gridsize=34,
        bins="log",
        cmap="Greens",
        mincnt=1,
    )
    eq_line = np.linspace(0, 200, 50)
    axes[1].plot(
        eq_line,
        eq_line,
        color=COLOR_DEFAULT,
        linestyle="--",
        linewidth=1.4,
        label="Full payoff line",
    )
    axes[1].set_title("Lagged: BILL_AMT2 (Aug) vs. PAY_AMT1 (Sep)")
    axes[1].set_xlabel("BILL_AMT2 (k NT$, <=500k shown)")
    axes[1].set_ylabel("PAY_AMT1 (k NT$, <=200k shown)")
    axes[1].legend(fontsize=8, loc="upper left", frameon=True, facecolor="white")
    fig.colorbar(hb2, ax=axes[1], label="log10(count)", shrink=0.82)

    p0_pay = df.groupby("PAY_0")["PAY_AMT1"].agg(
        median="median",
        zero_pct=lambda s: float((s == 0).mean() * 100.0),
    )
    x_codes = [str(int(c)) for c in p0_pay.index]
    axes[2].bar(
        x_codes,
        p0_pay["zero_pct"].values,
        color=COLOR_SLATE,
        alpha=0.85,
        edgecolor="#1A202C",
        linewidth=0.5,
    )
    axes[2].set_title("Zero Payment (PAY_AMT1=0) by PAY_0", fontsize=11)
    axes[2].set_xlabel("PAY_0 Status Code")
    axes[2].set_ylabel("Accounts with PAY_AMT1 == 0 (%)")
    axes[2].set_ylim(0, 105)
    axes[2].grid(axis="x", visible=False)
    sns.despine(ax=axes[2])

    fig.suptitle(
        "Cross-Variable Financial Behavior Relationships", fontsize=12.8, fontweight="bold"
    )
    paths.append(_finish_figure(fig, mv_dir / "financial_behavior_relationships.png"))
    return paths


def _plot_outlier_figures(df: pd.DataFrame, outlier_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    ol_dir = out_dir / "outliers"

    # 18. IQR outlier percentages + normalized boxplots (signed-log view for scale comparability)
    ordered_cols = ["LIMIT_BAL", "AGE", *CHRONO_BILL_COLUMNS, *CHRONO_PAY_AMT_COLUMNS]
    ol_sorted = outlier_df.set_index("column").loc[ordered_cols].reset_index()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    signed_data = [_signed_log1p(df[c]) for c in ordered_cols]
    bp = ax1.boxplot(
        signed_data,
        orientation="horizontal",
        patch_artist=True,
        flierprops={"marker": ".", "markersize": 2, "alpha": 0.25, "markerfacecolor": COLOR_SLATE},
    )
    for patch, col in zip(bp["boxes"], ordered_cols, strict=True):
        if col == "AGE":
            patch.set_facecolor("#F6E05E")
        elif col == "LIMIT_BAL":
            patch.set_facecolor("#81E6D9")
        elif col.startswith("BILL_AMT"):
            patch.set_facecolor("#90CDF4")
        else:
            patch.set_facecolor("#FEB2B2")
    ax1.set_yticks(range(1, len(ordered_cols) + 1), ordered_cols)
    ax1.invert_yaxis()
    ax1.set_title("Signed-Log1p Spread & Tail Structure (Viz Only)")
    ax1.set_xlabel("sign(x) * log1p(|x|)")
    sns.despine(ax=ax1)

    bar_colors = [
        COLOR_AUDIT
        if c == "AGE"
        else (
            COLOR_NEUTRAL
            if c == "LIMIT_BAL"
            else (COLOR_NON_DEFAULT if c.startswith("BILL_AMT") else COLOR_DEFAULT)
        )
        for c in ol_sorted["column"]
    ]
    bars = ax2.barh(
        ol_sorted["column"],
        ol_sorted["outlier_pct"],
        color=bar_colors,
        edgecolor="#1A202C",
        linewidth=0.4,
    )
    for bar, cnt, pct in zip(
        bars, ol_sorted["total_outlier_count"], ol_sorted["outlier_pct"], strict=True
    ):
        ax2.text(
            pct + 0.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.2f}% ({cnt:,})",
            va="center",
            fontsize=7.6,
        )
    ax2.invert_yaxis()
    ax2.set_title("IQR (1.5×) Flagged Observations (Raw Scale)")
    ax2.set_xlabel("% of Observations Outside [Q1-1.5×IQR, Q3+1.5×IQR]")
    ax2.set_xlim(0, float(ol_sorted["outlier_pct"].max()) * 1.38)
    ax2.grid(axis="y", visible=False)
    sns.despine(ax=ax2)

    fig.suptitle(
        "Systematic Outlier Investigation — No Observations Removed",
        fontsize=12.8,
        fontweight="bold",
    )
    paths.append(_finish_figure(fig, ol_dir / "monetary_boxplots_outliers.png"))

    # 19. Bill statement edge cases & associated default rates
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    x = np.arange(len(CHRONO_MONTH_LABELS))
    neg_counts = [int((df[c] < 0).sum()) for c in CHRONO_BILL_COLUMNS]
    zero_counts = [int((df[c] == 0).sum()) for c in CHRONO_BILL_COLUMNS]
    over_counts = [int((df[c] > df["LIMIT_BAL"]).sum()) for c in CHRONO_BILL_COLUMNS]
    w = 0.27
    ax1.bar(x - w, neg_counts, width=w, color=COLOR_AUDIT, label="Negative (< 0)")
    ax1.bar(x, zero_counts, width=w, color=COLOR_SLATE, label="Zero (== 0)")
    ax1.bar(x + w, over_counts, width=w, color=COLOR_DEFAULT, label="Over Limit (> LIMIT_BAL)")
    ax1.set_xticks(x, list(CHRONO_MONTH_LABELS), rotation=20)
    ax1.set_title("Bill Statement Edge-Case Counts (Apr → Sep 2005)")
    ax1.set_ylabel("Number of Accounts")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.legend(frameon=True, facecolor="white")
    ax1.grid(axis="x", visible=False)
    sns.despine(ax=ax1)

    b1_cat = np.where(
        df["BILL_AMT1"] < 0,
        "Negative\n(< 0)",
        np.where(
            df["BILL_AMT1"] == 0,
            "Zero\n(== 0)",
            np.where(
                df["BILL_AMT1"] > df["LIMIT_BAL"],
                "Over Limit\n(> LIMIT_BAL)",
                "Normal\n(0 < b <= lim)",
            ),
        ),
    )
    order = [
        "Negative\n(< 0)",
        "Zero\n(== 0)",
        "Normal\n(0 < b <= lim)",
        "Over Limit\n(> LIMIT_BAL)",
    ]
    grp = df.assign(cat=b1_cat).groupby("cat")[TARGET_COLUMN].agg(["count", "sum"]).reindex(order)
    rates = (grp["sum"] / grp["count"]) * 100.0
    base_rate = float(df[TARGET_COLUMN].mean() * 100.0)
    bars = ax2.bar(
        order,
        rates.values,
        color=[COLOR_AUDIT, COLOR_SLATE, COLOR_NON_DEFAULT, COLOR_DEFAULT],
        edgecolor="#1A202C",
        linewidth=0.5,
    )
    ax2.axhline(
        base_rate,
        color=COLOR_SLATE,
        linestyle="--",
        linewidth=1.3,
        label=f"Overall: {base_rate:.2f}%",
    )
    for bar, n, rt in zip(bars, grp["count"].values, rates.values, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            rt + 0.9,
            f"{rt:.1f}%\n(n={n:,})",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "none",
            },
        )
    ax2.set_title("Default Rate by BILL_AMT1 (Sep 2005) Edge-Case Group")
    ax2.set_ylabel("Default Rate (%)")
    ax2.set_ylim(0, max(rates.values) * 1.28)
    ax2.legend(frameon=True, facecolor="white")
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2)
    paths.append(_finish_figure(fig, ol_dir / "bill_amt_edge_cases.png"))
    return paths


def _plot_fairness_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    f_dir = out_dir / "fairness"
    base_rate = float(df[TARGET_COLUMN].mean() * 100.0)

    age_bin = pd.cut(
        df["AGE"],
        bins=list(AGE_BIN_EDGES),
        labels=list(AGE_BIN_LABELS),
        include_lowest=False,
        right=True,
    )
    work = df.assign(AGE_BIN=age_bin)

    panels: list[tuple[str, dict[Any, str] | None, str, list[Any] | None]] = [
        ("SEX", SEX_LABELS, "SEX (Audit-Only)", None),
        ("EDUCATION", EDUCATION_LABELS, "EDUCATION (Raw Codes, Audit-Only)", None),
        ("MARRIAGE", MARRIAGE_LABELS, "MARRIAGE (Raw Codes, Audit-Only)", None),
        ("AGE_BIN", None, "AGE Bands (Audit-Only)", list(AGE_BIN_LABELS)),
    ]

    # 20. Default rates by demographic group with 95% Wilson CI & small-sample flags
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    for ax, (col, lmap, title, order) in zip(axes.ravel(), panels, strict=True):
        grp = work.groupby(col, observed=True)[TARGET_COLUMN].agg(["count", "sum"])
        if order is not None:
            grp = grp.reindex(order)
        rates = (grp["sum"] / grp["count"]) * 100.0
        cis = [wilson_ci(int(s), int(n)) for s, n in zip(grp["sum"], grp["count"], strict=True)]
        err_low = [max(0.0, r - lo * 100.0) for r, (lo, _) in zip(rates, cis, strict=True)]
        err_high = [max(0.0, hi * 100.0 - r) for r, (_, hi) in zip(rates, cis, strict=True)]
        labels = [lmap.get(int(k), str(k)) if lmap else str(k) for k in grp.index]
        colors = [COLOR_SLATE if n < 100 else COLOR_AUDIT for n in grp["count"]]
        hatches = ["//" if n < 100 else "" for n in grp["count"]]

        bars = ax.bar(
            labels,
            rates.values,
            yerr=[err_low, err_high],
            capsize=3,
            color=colors,
            edgecolor="#1A202C",
            linewidth=0.5,
        )
        for bar, h in zip(bars, hatches, strict=True):
            bar.set_hatch(h)
        ax.axhline(
            base_rate,
            color=COLOR_DEFAULT,
            linestyle="--",
            linewidth=1.3,
            label=f"Portfolio: {base_rate:.2f}%",
        )
        for i, (cnt, rt, eh) in enumerate(zip(grp["count"], rates.values, err_high, strict=True)):
            ax.text(
                i,
                rt + eh + 1.0,
                f"{rt:.1f}%\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=7.2,
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "white",
                    "alpha": 0.9,
                    "edgecolor": "none",
                },
            )
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Observed Default Rate (%)")
        ax.set_ylim(
            0, max(float(r + eh) for r, eh in zip(rates.values, err_high, strict=True)) * 1.24 + 3
        )
        ax.tick_params(axis="x", rotation=22)
        ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)

    fig.suptitle(
        "Exploratory Fairness Analysis: Observed Default Rates (Excluded from Model)",
        fontsize=13,
        fontweight="bold",
    )
    paths.append(
        _finish_figure(
            fig,
            f_dir / "fairness_default_rates_by_demographics.png",
            (
                "Hatched gray bars: n < 100 (wide CIs; interpret cautiously). "
                f"Not approval to use demographics in modeling | {SOURCE_CAPTION}"
            ),
        )
    )

    # 21. Financial proxy indicators across demographic groups
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8))
    for ax, (col, lmap, title, order) in zip(axes.ravel(), panels, strict=True):
        grp = work.groupby(col, observed=True).agg(
            count=(TARGET_COLUMN, "count"),
            med_limit=("LIMIT_BAL", lambda s: float(s.median()) / 1_000.0),
            delay_pct=("PAY_0", lambda s: float((s >= 1).mean() * 100.0)),
        )
        if order is not None:
            grp = grp.reindex(order)
        labels = [lmap.get(int(k), str(k)) if lmap else str(k) for k in grp.index]
        x = np.arange(len(labels))
        ax_r = ax.twinx()
        ax.bar(
            x - 0.18,
            grp["med_limit"].values,
            width=0.36,
            color=COLOR_NON_DEFAULT,
            alpha=0.85,
            label="Median LIMIT_BAL (k NT$)",
        )
        ax_r.bar(
            x + 0.18,
            grp["delay_pct"].values,
            width=0.36,
            color=COLOR_DEFAULT,
            alpha=0.80,
            label="% PAY_0 >= 1 (Sep delay)",
        )
        ax.set_xticks(x, labels, rotation=22)
        ax.set_title(f"{title} — Financial Proxy Check", fontsize=10.5)
        ax.set_ylabel("Median LIMIT_BAL (k NT$)", color=COLOR_NON_DEFAULT)
        ax_r.set_ylabel("% Delayed (PAY_0 >= 1)", color=COLOR_DEFAULT)
        ax.grid(axis="x", visible=False)
        ax_r.grid(False)
        sns.despine(ax=ax, right=False)

    from matplotlib.patches import Patch

    proxy_handles = [
        Patch(facecolor=COLOR_NON_DEFAULT, alpha=0.85, label="Median LIMIT_BAL (k NT$)"),
        Patch(facecolor=COLOR_DEFAULT, alpha=0.80, label="% Delayed (PAY_0 >= 1, Sep 2005)"),
    ]
    fig.legend(
        handles=proxy_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Why Excluding Demographics Alone Cannot Guarantee Fairness (Financial Proxies)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    proxy_caption = (
        "Shows primary financial predictors vary across demographic groups; "
        f"formal fairness audit required after modeling | {SOURCE_CAPTION}"
    )
    max_chars = max(72, int(fig.get_figwidth() * 14.5))
    fig.text(
        0.5,
        0.012,
        textwrap.fill(proxy_caption, width=max_chars),
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#4A5568",
    )
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.90))
    f_dir.mkdir(parents=True, exist_ok=True)
    proxy_out = f_dir / "fairness_financial_proxies.png"
    fig.savefig(proxy_out, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    paths.append(proxy_out)
    return paths


def generate_all_phase03_figures(
    df: pd.DataFrame,
    corr_results: dict[str, Any],
    monthly_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Generate and save every Phase 03 EDA figure, returning saved paths."""
    configure_plot_style()
    paths: list[Path] = []
    paths.extend(_plot_target_figures(df, output_dir))
    paths.extend(_plot_univariate_figures(df, output_dir))
    paths.extend(_plot_bivariate_figures(df, output_dir))
    paths.extend(_plot_multivariate_figures(df, corr_results, monthly_df, output_dir))
    paths.extend(_plot_outlier_figures(df, outlier_df, output_dir))
    paths.extend(_plot_fairness_figures(df, output_dir))
    return paths
