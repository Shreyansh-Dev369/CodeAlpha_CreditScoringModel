"""Three-layer design token system for Credit Risk Studio (light quantitative theme).

Layers:
  1. Primitive tokens: raw color, typography, spacing, radius, and elevation values.
  2. Semantic tokens: role aliases (canvas, surface, ink, primary, status).
  3. Component tokens: CSS rules targeting reusable layout primitives and Streamlit widgets.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Primitive & Semantic Color Tokens (WCAG 2.2 AA verified >= 4.5:1 text)
# ---------------------------------------------------------------------------
BG_CANVAS = "#F4F5F7"
BG_SURFACE = "#FFFFFF"
BG_SUBTLE = "#ECEFF3"
BG_SIDEBAR = "#FFFFFF"

BORDER_HAIRLINE = "#DCE1E7"
BORDER_STRONG = "#B7C0CC"

INK_PRIMARY = "#121821"
INK_SECONDARY = "#434D5B"
INK_MUTED = "#5E6877"

ACCENT_PRIMARY = "#163A5F"
ACCENT_HOVER = "#0E2740"
ACCENT_SOFT = "#EBF0F6"
ACCENT_SECONDARY = "#2B6B7A"

STATUS_LOW = "#1D5E47"
STATUS_LOW_BG = "#E9F4EF"
STATUS_LOW_BORDER = "#B6D8C9"

STATUS_HIGH = "#9E3326"
STATUS_HIGH_BG = "#FAECEB"
STATUS_HIGH_BORDER = "#E3BCB7"

STATUS_CAUTION = "#7D530E"
STATUS_CAUTION_BG = "#FAF3E3"
STATUS_CAUTION_BORDER = "#E5D2A7"

NEUTRAL_MUTED_BAR = "#9AA5B4"
FONT_SANS_CSS = (
    "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
FONT_MONO_CSS = "'IBM Plex Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"

# Shared Matplotlib configuration matching CSS tokens
CHART_TOKENS: dict[str, str] = {
    "bg": BG_SURFACE,
    "grid": "#E5E9EF",
    "axis": BORDER_STRONG,
    "ink": INK_PRIMARY,
    "ink_secondary": INK_SECONDARY,
    "ink_muted": INK_MUTED,
    "primary": ACCENT_PRIMARY,
    "secondary": ACCENT_SECONDARY,
    "low": STATUS_LOW,
    "low_bg": STATUS_LOW_BG,
    "high": STATUS_HIGH,
    "high_bg": STATUS_HIGH_BG,
    "caution": STATUS_CAUTION,
    "muted_bar": NEUTRAL_MUTED_BAR,
}

GOOGLE_FONTS_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&'
    'family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">'
)


def build_stylesheet() -> str:
    """Return the complete token-driven CSS stylesheet for Credit Risk Studio."""
    raw_css = f"""
<style>
  :root {{
    /* Primitive palette */
    --crs-canvas: {BG_CANVAS};
    --crs-surface: {BG_SURFACE};
    --crs-subtle: {BG_SUBTLE};
    --crs-sidebar: {BG_SIDEBAR};
    --crs-border: {BORDER_HAIRLINE};
    --crs-border-strong: {BORDER_STRONG};

    /* Ink scale */
    --crs-ink: {INK_PRIMARY};
    --crs-ink-2: {INK_SECONDARY};
    --crs-ink-muted: {INK_MUTED};

    /* Brand & semantic accents */
    --crs-accent: {ACCENT_PRIMARY};
    --crs-accent-hover: {ACCENT_HOVER};
    --crs-accent-soft: {ACCENT_SOFT};
    --crs-accent-2: {ACCENT_SECONDARY};

    --crs-low: {STATUS_LOW};
    --crs-low-bg: {STATUS_LOW_BG};
    --crs-low-border: {STATUS_LOW_BORDER};
    --crs-high: {STATUS_HIGH};
    --crs-high-bg: {STATUS_HIGH_BG};
    --crs-high-border: {STATUS_HIGH_BORDER};
    --crs-caution: {STATUS_CAUTION};
    --crs-caution-bg: {STATUS_CAUTION_BG};
    --crs-caution-border: {STATUS_CAUTION_BORDER};

    /* Typography */
    --crs-font-sans: {FONT_SANS_CSS};
    --crs-font-mono: {FONT_MONO_CSS};

    /* Spacing scale (4px base) */
    --crs-sp-1: 4px;
    --crs-sp-2: 8px;
    --crs-sp-3: 12px;
    --crs-sp-4: 16px;
    --crs-sp-6: 24px;
    --crs-sp-8: 32px;
    --crs-sp-12: 48px;

    /* Radii (restrained institutional geometry) */
    --crs-r-xs: 2px;
    --crs-r-sm: 4px;
    --crs-r-md: 6px;

    /* Elevation */
    --crs-shadow-xs: 0 1px 2px rgba(18, 24, 33, 0.04);
  }}

  html, body, [class*="stApp"], .stMarkdown, button, input, select, textarea {{
    font-family: var(--crs-font-sans);
  }}

  .stApp {{
    background-color: var(--crs-canvas);
    color: var(--crs-ink);
  }}

  .block-container {{
    padding-top: 2.0rem;
    padding-bottom: 3.0rem;
    padding-left: 2.25rem;
    padding-right: 2.25rem;
    max-width: 1180px;
    width: 100%;
  }}

  /* Top Streamlit chrome restraint (keep sidebar collapse toggle accessible!) */
  header[data-testid="stHeader"] {{
    background-color: var(--crs-canvas);
    border-bottom: 1px solid transparent;
  }}

  /* Accessible focus indicators */
  button:focus-visible,
  a:focus-visible,
  input:focus-visible,
  select:focus-visible,
  [role="tab"]:focus-visible,
  [role="radio"]:focus-visible {{
    outline: 2px solid var(--crs-accent) !important;
    outline-offset: 2px !important;
  }}

  /* Motion safety */
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
      animation-duration: 0.01ms !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }}
  }}

  /* Sidebar navigation rail */
  section[data-testid="stSidebar"] {{
    background-color: var(--crs-sidebar);
    border-right: 1px solid var(--crs-border);
    box-sizing: border-box;
  }}
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
    box-sizing: border-box;
  }}
  section[data-testid="stSidebar"] .block-container {{
    padding: 1.5rem 1.15rem 2rem 1.15rem;
    box-sizing: border-box;
  }}
  .crs-brand {{
    padding-bottom: 1rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--crs-border);
  }}
  .crs-brand-mark {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .crs-brand-square {{
    width: 22px;
    height: 22px;
    background: var(--crs-accent);
    border-radius: var(--crs-r-xs);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .crs-brand-name {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--crs-ink);
    letter-spacing: -0.01em;
    line-height: 1.2;
  }}
  .crs-brand-sub {{
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    line-height: 1.35;
    margin: 2px 0 0 32px;
  }}

  /* Style Streamlit 1.69 React Aria sidebar radio as clean institutional navigation */
  [data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 3px;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
    padding: 8px 11px;
    border-radius: var(--crs-r-sm);
    border: 1px solid transparent;
    transition: background-color 120ms ease, border-color 120ms ease;
    cursor: pointer;
    margin: 0;
    width: 100%;
    box-sizing: border-box;
    display: flex;
    align-items: center;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
    background-color: var(--crs-subtle);
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
  [data-testid="stSidebar"] div[data-selected="true"] > label[data-testid="stRadioOption"] {{
    background-color: var(--crs-accent-soft) !important;
    border-color: #C7D4E4 !important;
  }}
  /* Hide the circular React Aria radio indicator cleanly while keeping accessibility */
  [data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{
    position: absolute !important;
    opacity: 0 !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    pointer-events: none !important;
    margin: 0 !important;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
    font-size: 0.87rem;
    font-weight: 500;
    color: var(--crs-ink-2);
    margin: 0;
    line-height: 1.35;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
  [data-testid="stSidebar"] div[data-selected="true"] > label[data-testid="stRadioOption"] p {{
    color: var(--crs-accent) !important;
    font-weight: 600 !important;
  }}
  /* Fallback for BaseWeb-based Streamlit builds */
  [data-testid="stSidebar"] label[data-baseweb="radio"] {{
    padding: 8px 11px;
    border-radius: var(--crs-r-sm);
    border: 1px solid transparent;
    width: 100%;
    box-sizing: border-box;
  }}
  [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {{
    background-color: var(--crs-accent-soft) !important;
    border-color: #C7D4E4 !important;
  }}
  [data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-of-type {{
    display: none !important;
  }}

  .crs-sidebar-meta {{
    margin-top: 1.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--crs-border);
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    line-height: 1.55;
  }}
  .crs-sidebar-meta-row {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 2px 0;
  }}
  .crs-sidebar-meta-val {{
    font-family: var(--crs-font-mono);
    font-size: 0.75rem;
    color: var(--crs-ink-2);
    font-variant-numeric: tabular-nums;
  }}

  /* Page Header (clean light-ground editorial rule, no dark banner slab) */
  .crs-page-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    padding-bottom: 1.1rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--crs-border-strong);
  }}
  .crs-page-title {{
    font-size: 1.65rem;
    font-weight: 600;
    color: var(--crs-ink);
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0 0 0.35rem 0;
  }}
  .crs-page-subtitle {{
    font-size: 0.94rem;
    color: var(--crs-ink-2);
    line-height: 1.5;
    margin: 0;
    max-width: 68ch;
  }}
  .crs-header-meta {{
    text-align: right;
    flex-shrink: 0;
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    line-height: 1.45;
  }}
  .crs-header-meta strong {{
    display: block;
    font-family: var(--crs-font-mono);
    font-size: 0.79rem;
    font-weight: 500;
    color: var(--crs-ink);
  }}

  /* Section Headings */
  .crs-section-head {{
    margin: 1.75rem 0 0.8rem 0;
  }}
  .crs-section-head h2, .crs-section-head h3 {{
    font-size: 1.08rem;
    font-weight: 600;
    color: var(--crs-ink);
    letter-spacing: -0.01em;
    margin: 0 0 0.2rem 0;
    line-height: 1.3;
  }}
  .crs-section-head p {{
    font-size: 0.85rem;
    color: var(--crs-ink-muted);
    margin: 0;
    line-height: 1.48;
    max-width: 74ch;
  }}

  /* Hairline-divided Metric Ledger (replaces generic SaaS KPI card grid) */
  .crs-ledger {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    box-shadow: var(--crs-shadow-xs);
    margin: 0 0 1.4rem 0;
    overflow: hidden;
  }}
  .crs-ledger-3 {{
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }}
  .crs-ledger-cell {{
    padding: 1.05rem 1.25rem;
    border-right: 1px solid var(--crs-border);
    min-width: 0;
  }}
  .crs-ledger-cell:last-child {{
    border-right: none;
  }}
  .crs-ledger-label {{
    font-size: 0.79rem;
    font-weight: 500;
    color: var(--crs-ink-muted);
    margin-bottom: 0.3rem;
    line-height: 1.3;
  }}
  .crs-ledger-value {{
    font-size: 1.42rem;
    font-weight: 600;
    color: var(--crs-ink);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.018em;
    line-height: 1.2;
    white-space: nowrap;
  }}
  .crs-ledger-note {{
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    margin-top: 0.3rem;
    line-height: 1.35;
  }}

  /* Surface Panel (flat sheet with hairline border) */
  .crs-panel {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: var(--crs-shadow-xs);
  }}
  .crs-panel-subtle {{
    background: var(--crs-subtle);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 1.0rem 1.2rem;
    margin-bottom: 1rem;
  }}
  .crs-panel-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--crs-ink);
    margin: 0 0 0.55rem 0;
  }}
  .crs-prose {{
    font-size: 0.91rem;
    color: var(--crs-ink-2);
    line-height: 1.6;
    max-width: 72ch;
    margin: 0 0 0.65rem 0;
  }}
  .crs-list {{
    margin: 0.25rem 0 0 0;
    padding-left: 1.15rem;
    font-size: 0.88rem;
    color: var(--crs-ink-2);
    line-height: 1.62;
  }}
  .crs-list li {{
    margin-bottom: 0.28rem;
  }}

  /* Callout Banners (restrained left border, high contrast) */
  .crs-callout {{
    padding: 0.85rem 1.05rem;
    border-radius: var(--crs-r-sm);
    border: 1px solid var(--crs-border);
    border-left: 3px solid var(--crs-accent);
    background: var(--crs-surface);
    font-size: 0.85rem;
    line-height: 1.5;
    color: var(--crs-ink-2);
    margin: 0.75rem 0 1.2rem 0;
  }}
  .crs-callout strong {{
    color: var(--crs-ink);
    font-weight: 600;
  }}
  .crs-callout-caution {{
    background: var(--crs-caution-bg);
    border-color: var(--crs-caution-border);
    border-left-color: var(--crs-caution);
    color: #493008;
  }}
  .crs-callout-caution strong {{
    color: #3A2506;
  }}
  .crs-callout-low {{
    background: var(--crs-low-bg);
    border-color: var(--crs-low-border);
    border-left-color: var(--crs-low);
    color: #143F30;
  }}
  .crs-callout-high {{
    background: var(--crs-high-bg);
    border-color: var(--crs-high-border);
    border-left-color: var(--crs-high);
    color: #5E1E16;
  }}

  /* Semantic Status Pill (sparing use: risk label, small-sample flag, outcome) */
  .crs-pill {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: var(--crs-r-xs);
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.3;
    border: 1px solid var(--crs-border);
    background: var(--crs-subtle);
    color: var(--crs-ink-2);
  }}
  .crs-pill-low {{
    background: var(--crs-low-bg);
    border-color: var(--crs-low-border);
    color: var(--crs-low);
  }}
  .crs-pill-high {{
    background: var(--crs-high-bg);
    border-color: var(--crs-high-border);
    color: var(--crs-high);
  }}
  .crs-pill-caution {{
    background: var(--crs-caution-bg);
    border-color: var(--crs-caution-border);
    color: var(--crs-caution);
  }}

  /* Analytical Prediction Report Header */
  .crs-report-shell {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border-strong);
    border-radius: var(--crs-r-md);
    padding: 1.4rem 1.55rem;
    margin: 1rem 0 1.25rem 0;
    box-shadow: var(--crs-shadow-xs);
  }}
  .crs-report-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 24px;
    flex-wrap: wrap;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--crs-border);
    margin-bottom: 1rem;
  }}
  .crs-prob-label {{
    font-size: 0.80rem;
    font-weight: 500;
    color: var(--crs-ink-muted);
    margin-bottom: 0.25rem;
  }}
  .crs-prob-value {{
    font-size: 2.35rem;
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    color: var(--crs-ink);
  }}
  .crs-prob-sub {{
    font-size: 0.82rem;
    color: var(--crs-ink-muted);
    margin-top: 0.3rem;
  }}
  .crs-report-class {{
    min-width: 240px;
    max-width: 360px;
  }}
  .crs-report-class-note {{
    font-size: 0.83rem;
    color: var(--crs-ink-2);
    line-height: 1.48;
    margin-top: 0.45rem;
  }}

  /* Semantic HTML Data & Key-Value Tables (responsive, zero clipping) */
  .crs-table-wrap {{
    width: 100%;
    overflow-x: auto;
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    box-shadow: var(--crs-shadow-xs);
    margin: 0 0 0.5rem 0;
  }}
  .crs-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.83rem;
    line-height: 1.4;
    color: var(--crs-ink);
    margin: 0 !important;
    border: none !important;
  }}
  .crs-table th {{
    text-align: left;
    font-weight: 600;
    font-size: 0.77rem;
    color: var(--crs-ink-2);
    background: var(--crs-subtle);
    padding: 0.62rem 0.78rem;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid var(--crs-border-strong) !important;
    white-space: nowrap;
  }}
  .crs-table th.num, .crs-table td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .crs-table td {{
    padding: 0.56rem 0.78rem;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid var(--crs-border) !important;
    color: var(--crs-ink-2);
    vertical-align: top;
  }}
  .crs-table tbody tr:last-child td {{
    border-bottom: none !important;
  }}
  .crs-table tr:hover td {{
    background: #FAFBFD;
  }}
  .crs-table td.strong {{
    color: var(--crs-ink);
    font-weight: 500;
  }}
  .crs-table td.mono {{
    font-family: var(--crs-font-mono);
    font-size: 0.78rem;
    color: var(--crs-ink);
  }}
  .crs-table-caption {{
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    margin: 0.35rem 0 1.0rem 0;
    line-height: 1.45;
  }}

  /* Process Flow Strip (Overview & About — real chronological phases) */
  .crs-flow {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 0.4rem 0 1.2rem 0;
  }}
  .crs-flow-step {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-top: 2px solid var(--crs-accent);
    border-radius: var(--crs-r-sm);
    padding: 0.75rem 0.85rem;
  }}
  .crs-flow-idx {{
    font-family: var(--crs-font-mono);
    font-size: 0.72rem;
    color: var(--crs-accent);
    font-weight: 500;
    margin-bottom: 0.25rem;
  }}
  .crs-flow-title {{
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--crs-ink);
    margin-bottom: 0.2rem;
  }}
  .crs-flow-desc {{
    font-size: 0.77rem;
    color: var(--crs-ink-muted);
    line-height: 1.4;
  }}

  /* Native Streamlit widget refinement */
  .stButton > button[kind="primary"],
  .stFormSubmitButton > button[kind="primary"] {{
    background-color: var(--crs-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--crs-accent) !important;
    border-radius: var(--crs-r-sm) !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.5rem 1.2rem !important;
    transition: background-color 120ms ease, border-color 120ms ease !important;
  }}
  .stButton > button[kind="primary"]:hover,
  .stFormSubmitButton > button[kind="primary"]:hover {{
    background-color: var(--crs-accent-hover) !important;
    border-color: var(--crs-accent-hover) !important;
  }}
  .stButton > button[kind="secondary"] {{
    background-color: var(--crs-surface) !important;
    color: var(--crs-ink) !important;
    border: 1px solid var(--crs-border-strong) !important;
    border-radius: var(--crs-r-sm) !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
  }}
  .stButton > button[kind="secondary"]:hover {{
    background-color: var(--crs-subtle) !important;
  }}

  /* Clean form border & tabs */
  div[data-testid="stForm"] {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 1.25rem 1.4rem;
    box-shadow: var(--crs-shadow-xs);
  }}
  button[data-baseweb="tab"] {{
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: var(--crs-ink-muted) !important;
    padding: 0.55rem 0.8rem !important;
  }}
  button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--crs-accent) !important;
    font-weight: 600 !important;
  }}
  div[data-baseweb="tab-highlight"] {{
    background-color: var(--crs-accent) !important;
  }}

  /* Footer */
  .crs-footer {{
    margin-top: 2.6rem;
    padding-top: 1rem;
    border-top: 1px solid var(--crs-border);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    line-height: 1.5;
  }}

  /* Chart frame */
  .crs-chart-note {{
    font-size: 0.78rem;
    color: var(--crs-ink-muted);
    margin: 0.25rem 0 0.85rem 0;
    line-height: 1.45;
  }}

  /* Responsive breakpoints */
  @media (max-width: 960px) {{
    .block-container {{
      padding: 1.4rem 1.25rem 2.25rem 1.25rem;
    }}
    .crs-ledger {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .crs-ledger-cell:nth-child(2) {{
      border-right: none;
    }}
    .crs-ledger-cell:nth-child(1),
    .crs-ledger-cell:nth-child(2) {{
      border-bottom: 1px solid var(--crs-border);
    }}
    .crs-ledger-3 {{
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .crs-ledger-3 .crs-ledger-cell:nth-child(2) {{
      border-right: 1px solid var(--crs-border);
      border-bottom: none;
    }}
    .crs-ledger-3 .crs-ledger-cell:nth-child(1) {{
      border-bottom: none;
    }}
    .crs-flow {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .crs-page-header {{
      flex-direction: column;
      align-items: flex-start;
      gap: 8px;
    }}
    .crs-header-meta {{
      text-align: left;
    }}
  }}

  @media (max-width: 640px) {{
    .block-container {{
      padding: 1.1rem 0.85rem 2rem 0.85rem;
    }}
    .crs-page-title {{
      font-size: 1.38rem;
    }}
    .crs-ledger, .crs-ledger-3 {{
      grid-template-columns: 1fr;
    }}
    .crs-ledger-cell {{
      border-right: none !important;
      border-bottom: 1px solid var(--crs-border);
      padding: 0.8rem 1rem;
    }}
    .crs-ledger-cell:last-child {{
      border-bottom: none;
    }}
    .crs-flow {{
      grid-template-columns: 1fr;
    }}
    .crs-report-shell {{
      padding: 1rem 1.05rem;
    }}
    .crs-prob-value {{
      font-size: 1.95rem;
    }}
    div[data-testid="stForm"] {{
      padding: 0.9rem 0.95rem;
    }}
  }}
</style>
"""
    # Strip blank lines & leading indentation so neither st.html nor Markdown ever breaks style
    compact = "\n".join(line.strip() for line in raw_css.splitlines() if line.strip())
    return f"{GOOGLE_FONTS_LINK}\n{compact}"
