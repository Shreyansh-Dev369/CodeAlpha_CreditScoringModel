"""Reusable, accessible semantic UI components for Credit Risk Studio (v2)."""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Literal

import streamlit as st

from src.app.design_tokens import build_stylesheet

Tone = Literal["neutral", "caution", "low", "high"]

# Minimalist architectural bar glyph mark (zero decorative emoji)
_BRAND_SVG = (
    '<svg width="13" height="13" viewBox="0 0 12 12" fill="none" aria-hidden="true">'
    '<rect x="1" y="6" width="2.4" height="5" rx="0.5" fill="#FFFFFF" opacity="0.82"/>'
    '<rect x="4.8" y="3.5" width="2.4" height="7.5" rx="0.5" fill="#FFFFFF" opacity="0.94"/>'
    '<rect x="8.6" y="1" width="2.4" height="10" rx="0.5" fill="#FFFFFF"/>'
    "</svg>"
)


def inject_design_system() -> None:
    """Inject token-driven CSS stylesheet, fonts, focus rings, motion, and responsive rules."""
    st.html(build_stylesheet())


def render_html_widget(
    html_doc: str,
    *,
    height: int | None = None,
    scrolling: bool = False,
    alt: str | None = None,
) -> None:
    """Render a self-contained HTML/SVG/JS widget sized dynamically to its content height."""
    _ = (height, scrolling)
    st.iframe(html_doc, width="stretch", height="content", alt=alt)


def render_sidebar_brand(title: str, subtitle: str) -> None:
    """Render minimal institutional wordmark header at the top of the sidebar."""
    t = html.escape(title)
    s = html.escape(subtitle)
    st.markdown(
        '<div class="crs-brand">'
        '<div class="crs-brand-mark">'
        f'<span class="crs-brand-square">{_BRAND_SVG}</span>'
        f'<span class="crs-brand-name">{t}</span>'
        "</div>"
        f'<div class="crs-brand-sub">{s}</div>'
        "</div>"
        '<div class="crs-nav-label">Workspace</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_model_meta(
    experiment_id: str,
    version: str,
    threshold: float,
    calibration: str,
) -> None:
    """Render compact verified-artifact summary card at the bottom of the navigation rail."""
    short_id = experiment_id.replace("P06-05-", "")
    rows = (
        ("Estimator", short_id),
        ("Release", f"v{version}"),
        ("Threshold", f"t* = {threshold:.2f}"),
        ("Calibration", calibration),
        ("Storage", "Stateless"),
    )
    items_html = "".join(
        '<div class="crs-sidebar-meta-row">'
        f"<span>{html.escape(k)}</span>"
        f'<span class="crs-sidebar-meta-val">{html.escape(v)}</span>'
        "</div>"
        for k, v in rows
    )
    st.markdown(
        '<div class="crs-sidebar-meta">'
        '<div class="crs-sidebar-meta-head">'
        "<span>Frozen Artifact</span>"
        '<span class="crs-verified-chip">'
        '<span class="crs-verified-dot"></span>SHA-256'
        "</span>"
        "</div>"
        f"{items_html}</div>",
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    meta_label: str | None = None,
    meta_value: str | None = None,
) -> None:
    """Render clean light-ground page header separated by an animated hairline rule."""
    meta_html = ""
    if meta_label and meta_value:
        meta_html = (
            '<div class="crs-header-meta">'
            f"<span>{html.escape(meta_label)}</span>"
            f"<strong>{html.escape(meta_value)}</strong>"
            "</div>"
        )
    st.markdown(
        '<div class="crs-page-header">'
        "<div>"
        f'<h1 class="crs-page-title">{html.escape(title)}</h1>'
        f'<p class="crs-page-subtitle">{html.escape(subtitle)}</p>'
        "</div>"
        f"{meta_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str | None = None) -> None:
    """Render consistent section heading with optional single-line context."""
    sub_html = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="crs-section-head"><h2>{html.escape(title)}</h2>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_metric_ledger(items: Sequence[tuple[str, str, str]]) -> None:
    """Render a horizontal hairline-divided metric strip (3 or 4 columns)."""
    cls = "crs-ledger crs-ledger-3" if len(items) == 3 else "crs-ledger"
    cells = "".join(
        '<div class="crs-ledger-cell">'
        f'<div class="crs-ledger-label">{html.escape(label)}</div>'
        f'<div class="crs-ledger-value">{html.escape(value)}</div>'
        f'<div class="crs-ledger-note">{html.escape(note)}</div>'
        "</div>"
        for label, value, note in items
    )
    st.markdown(f'<div class="{cls}">{cells}</div>', unsafe_allow_html=True)


def render_callout(title: str, body: str, *, tone: Tone = "neutral") -> None:
    """Render restrained left-accented institutional notice."""
    tone_cls = f" crs-callout-{tone}" if tone != "neutral" else ""
    st.markdown(
        f'<div class="crs-callout{tone_cls}" role="note">'
        f"<strong>{html.escape(title)}</strong> {html.escape(body)}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_status_pill(label: str, *, tone: Tone = "neutral") -> str:
    """Return escaped inline HTML for a subtle semantic status tag."""
    tone_cls = f" crs-pill-{tone}" if tone != "neutral" else ""
    return f'<span class="crs-pill{tone_cls}">{html.escape(label)}</span>'


def render_panel(title: str, body_html: str, *, subtle: bool = False) -> None:
    """Render a clean surface panel (callers must pass trusted or escaped inner HTML)."""
    cls = "crs-panel-subtle" if subtle else "crs-panel"
    st.markdown(
        f'<div class="{cls}"><div class="crs-panel-title">{html.escape(title)}</div>'
        f"{body_html}</div>",
        unsafe_allow_html=True,
    )


def render_equal_panel_pair(
    left: tuple[str, str],
    right: tuple[str, str],
) -> None:
    """Render two guaranteed equal-height panels side-by-side (responsive stack on mobile)."""
    lt, lb = left
    rt, rb = right
    st.markdown(
        '<div class="crs-two-col">'
        f'<div class="crs-panel"><div class="crs-panel-title">{html.escape(lt)}</div>{lb}</div>'
        f'<div class="crs-panel"><div class="crs-panel-title">{html.escape(rt)}</div>{rb}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_process_flow(steps: Sequence[tuple[str, str, str]]) -> None:
    """Render a real chronological pipeline strip (index, title, description)."""
    cards = "".join(
        '<div class="crs-flow-step">'
        f'<div class="crs-flow-idx">{html.escape(idx)}</div>'
        f'<div class="crs-flow-title">{html.escape(title)}</div>'
        f'<div class="crs-flow-desc">{html.escape(desc)}</div>'
        "</div>"
        for idx, title, desc in steps
    )
    st.markdown(f'<div class="crs-flow">{cards}</div>', unsafe_allow_html=True)


def render_data_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    numeric_cols: set[int] | None = None,
    strong_cols: set[int] | None = None,
    mono_cols: set[int] | None = None,
    nowrap_cols: set[int] | None = None,
    caption: str = "",
) -> None:
    """Render a responsive, accessible semantic HTML table with tabular numerals."""
    num_set = numeric_cols or set()
    str_set = strong_cols or set()
    mon_set = mono_cols or set()
    nw_set = nowrap_cols or set()

    th_html = "".join(
        f'<th scope="col" class="{"num" if i in num_set else ""}">{html.escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows: list[str] = []
    for row in rows:
        tds: list[str] = []
        for i, val in enumerate(row):
            classes: list[str] = []
            if i in num_set:
                classes.append("num")
            if i in str_set:
                classes.append("strong")
            if i in mon_set:
                classes.append("mono")
            if i in nw_set:
                classes.append("nowrap")
            cls_attr = f' class="{" ".join(classes)}"' if classes else ""
            content = val if val.startswith('<span class="crs-pill') else html.escape(val)
            tds.append(f"<td{cls_attr}>{content}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    cap_html = f'<div class="crs-table-caption">{html.escape(caption)}</div>' if caption else ""
    hint_html = (
        '<div class="crs-table-scroll-hint">Swipe table horizontally to view all columns →</div>'
        if len(headers) >= 4
        else ""
    )
    st.markdown(
        '<div class="crs-table-wrap">'
        '<table class="crs-table">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
        f"{hint_html}"
        f"{cap_html}",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render quiet hairline footer with attribution and privacy statement."""
    st.markdown(
        '<div class="crs-footer">'
        "<span>CodeAlpha ML Internship (ML-01). Educational demonstration on historical 2005 "
        "Taiwan credit-card data (UCI ID 350, DOI 10.24432/C55S3H, CC BY 4.0).</span>"
        "<span>No submitted inputs are stored, logged, or transmitted.</span>"
        "</div>",
        unsafe_allow_html=True,
    )
