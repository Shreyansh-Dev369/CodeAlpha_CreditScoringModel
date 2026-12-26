"""Reusable, accessible Streamlit UI components with restrained editorial styling."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

COLOR_NAVY = "#0F2942"
COLOR_PRIMARY = "#1F5A8A"
COLOR_TEAL = "#2A7B76"
COLOR_CRIMSON = "#C0392B"
COLOR_AMBER = "#9A6700"
COLOR_SLATE = "#4A5568"

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
        color: #1A202C;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
        width: 100%;
    }
    .cs-hero {
        background: #0F2942;
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 6px;
        border-left: 5px solid #2A7B76;
        margin-bottom: 1.25rem;
    }
    .cs-hero h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .cs-hero p {
        color: #E2E8F0;
        margin: 0;
        font-size: 0.96rem;
        line-height: 1.45;
    }
    .cs-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 1.0rem 1.1rem;
        margin-bottom: 0.9rem;
        min-height: 128px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        overflow-wrap: break-word;
    }
    .cs-metric-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #4A5568;
        font-weight: 600;
        margin-bottom: 0.22rem;
    }
    .cs-metric-value {
        font-size: 1.18rem;
        font-weight: 700;
        color: #0F2942;
        font-variant-numeric: tabular-nums;
        line-height: 1.25;
        white-space: nowrap;
    }
    .cs-metric-sub {
        font-size: 0.80rem;
        color: #4A5568;
        margin-top: 0.25rem;
    }
    .cs-badge-high {
        display: inline-block;
        background: #FDE8E8;
        color: #9B1C1C;
        border: 1px solid #F8B4B4;
        border-radius: 4px;
        padding: 0.25rem 0.65rem;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .cs-badge-low {
        display: inline-block;
        background: #E6F4F3;
        color: #1D5C58;
        border: 1px solid #A7D8D4;
        border-radius: 4px;
        padding: 0.25rem 0.65rem;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .cs-disclaimer {
        background: #FFFBEB;
        border: 1px solid #FCD34D;
        border-left: 4px solid #9A6700;
        color: #451A03;
        padding: 0.85rem 1.05rem;
        border-radius: 4px;
        font-size: 0.88rem;
        line-height: 1.45;
        margin: 0.75rem 0 1rem 0;
    }
    .cs-footer {
        margin-top: 2.2rem;
        padding-top: 0.85rem;
        border-top: 1px solid #E2E8F0;
        color: #4A5568;
        font-size: 0.80rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
</style>
"""


def inject_theme() -> None:
    """Inject restrained navy/teal/slate stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="cs-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="cs-metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f'<div class="cs-card">'
        f'<div class="cs-metric-label">{label}</div>'
        f'<div class="cs-metric-value">{value}</div>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        '<div class="cs-disclaimer">'
        "<strong>Educational Demonstration Only:</strong> Built on historical 2005 credit-card "
        "data from a single Taiwanese bank (UCI ID 350, NT$). This application does "
        "<strong>not</strong> issue loan approvals, rejections, or credit scores, and predictive "
        "performance does not guarantee fairness or modern generalizability."
        "</div>",
        unsafe_allow_html=True,
    )


def render_probability_bar_figure(probability: float, threshold: float) -> plt.Figure:
    """Create a clean horizontal probability-vs-threshold bar chart."""
    fig, ax = plt.subplots(figsize=(7.4, 1.55))
    ax.barh([0], [100.0], height=0.45, color="#E2E8F0", edgecolor="none")
    bar_color = COLOR_CRIMSON if probability >= threshold else COLOR_TEAL
    ax.barh([0], [probability * 100.0], height=0.45, color=bar_color, edgecolor="none")
    ax.plot(
        [threshold * 100.0, threshold * 100.0],
        [-0.28, 0.28],
        color=COLOR_NAVY,
        linestyle="--",
        linewidth=2.0,
    )
    ax.text(
        threshold * 100.0,
        0.33,
        f"Threshold t* = {threshold * 100.0:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_NAVY,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    ax.text(
        min(max(probability * 100.0, 4.0), 96.0),
        -0.36,
        f"Est. p = {probability * 100.0:.1f}%",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=bar_color,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, 0.65)
    ax.set_yticks([])
    ax.set_xlabel("Estimated Next-Month Default Probability (%)", fontsize=8.8, color=COLOR_SLATE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E0")
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    return fig


def render_local_drivers_figure(
    top_inc: list[dict[str, object]],
    top_dec: list[dict[str, object]],
    base_value: float,
    predicted_prob: float,
) -> plt.Figure:
    """Create a horizontal diverging bar chart of Saabas local feature contributions."""
    combined = sorted(
        list(top_inc[:4]) + list(top_dec[:4]),
        key=lambda d: abs(float(str(d["contribution"]))),
    )
    labels = [
        f"{d['feature']} ({d['feature_value']:.2g})"
        if isinstance(d["feature_value"], (int, float))
        else f"{d['feature']} (NaN)"
        for d in combined
    ]
    vals = [float(str(d["contribution"])) for d in combined]
    colors = [COLOR_CRIMSON if v >= 0 else COLOR_TEAL for v in vals]

    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.42 * len(combined) + 1.0)))
    ax.barh(labels, vals, color=colors, alpha=0.9)
    ax.axvline(0.0, color="#1A202C", linewidth=1.0)
    ax.set_xlabel("Saabas Tree-Path Contribution to P(default = 1)", fontsize=8.8)
    ax.set_title(
        f"Base Prior {base_value * 100.0:.1f}% → Estimated Risk {predicted_prob * 100.0:.1f}% "
        "(Red raises risk, Teal lowers risk)",
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    return fig


def render_footer() -> None:
    st.markdown(
        '<div class="cs-footer">'
        "CodeAlpha ML Internship (ML-01) · Dataset: UCI Default of Credit Card Clients "
        "(ID: 350, DOI: 10.24432/C55S3H, CC BY 4.0) · Yeh &amp; Lien (2009) · "
        "No submitted inputs are stored, logged, or transmitted."
        "</div>",
        unsafe_allow_html=True,
    )
