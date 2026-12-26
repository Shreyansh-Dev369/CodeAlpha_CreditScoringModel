"""Three-layer design token system for Credit Risk Studio (v2 — interactive & animated).

Layers:
  1. Primitive tokens: raw color, typography, spacing, radius, motion, and elevation values.
  2. Semantic tokens: role aliases (canvas, surface, ink, primary, semantic status).
  3. Component tokens: CSS rules targeting layout primitives, motion safety, and Streamlit UI.
"""

from __future__ import annotations

from urllib.parse import quote

# ---------------------------------------------------------------------------
# 1. Primitive & Semantic Color Tokens (WCAG 2.2 AA verified >= 4.5:1 text)
# ---------------------------------------------------------------------------
BG_CANVAS = "#F4F6F9"
BG_SURFACE = "#FFFFFF"
BG_SUBTLE = "#EDF1F5"
BG_SIDEBAR = "#FFFFFF"

BORDER_HAIRLINE = "#DCE2EA"
BORDER_STRONG = "#B8C3D1"

INK_PRIMARY = "#0F172A"
INK_SECONDARY = "#3B4758"
INK_MUTED = "#596577"

ACCENT_PRIMARY = "#143A5E"
ACCENT_HOVER = "#0D2842"
ACCENT_SOFT = "#EBF1F7"
ACCENT_SECONDARY = "#246E7D"

STATUS_LOW = "#185C45"
STATUS_LOW_BG = "#E8F4EF"
STATUS_LOW_BORDER = "#B4D8C8"

STATUS_HIGH = "#A03025"
STATUS_HIGH_BG = "#FBEEEC"
STATUS_HIGH_BORDER = "#E6BCB6"

STATUS_CAUTION = "#82550A"
STATUS_CAUTION_BG = "#FBF4E4"
STATUS_CAUTION_BORDER = "#E7D1A2"

NEUTRAL_MUTED_BAR = "#98A4B5"
FONT_SANS_CSS = (
    "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
FONT_MONO_CSS = "'IBM Plex Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"

# Shared chart/SVG/Matplotlib configuration matching CSS tokens
CHART_TOKENS: dict[str, str] = {
    "bg": BG_SURFACE,
    "canvas": BG_CANVAS,
    "subtle": BG_SUBTLE,
    "grid": "#E5EAF0",
    "axis": BORDER_STRONG,
    "ink": INK_PRIMARY,
    "ink_secondary": INK_SECONDARY,
    "ink_muted": INK_MUTED,
    "primary": ACCENT_PRIMARY,
    "primary_soft": ACCENT_SOFT,
    "secondary": ACCENT_SECONDARY,
    "low": STATUS_LOW,
    "low_bg": STATUS_LOW_BG,
    "low_border": STATUS_LOW_BORDER,
    "high": STATUS_HIGH,
    "high_bg": STATUS_HIGH_BG,
    "high_border": STATUS_HIGH_BORDER,
    "caution": STATUS_CAUTION,
    "caution_bg": STATUS_CAUTION_BG,
    "caution_border": STATUS_CAUTION_BORDER,
    "muted_bar": NEUTRAL_MUTED_BAR,
}

GOOGLE_FONTS_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&'
    'family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">'
)


def shared_widget_base_css() -> str:
    """Return shared self-contained CSS variables, typography, and motion rules for iframes."""
    return f"""
:root {{
  --crs-canvas: {BG_CANVAS};
  --crs-surface: {BG_SURFACE};
  --crs-subtle: {BG_SUBTLE};
  --crs-border: {BORDER_HAIRLINE};
  --crs-border-strong: {BORDER_STRONG};
  --crs-ink: {INK_PRIMARY};
  --crs-ink-2: {INK_SECONDARY};
  --crs-ink-muted: {INK_MUTED};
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
  --crs-muted-bar: {NEUTRAL_MUTED_BAR};
  --crs-font-sans: {FONT_SANS_CSS};
  --crs-font-mono: {FONT_MONO_CSS};
  --crs-ease: cubic-bezier(0.22, 1, 0.36, 1);
  --crs-ease-snap: cubic-bezier(0.16, 1, 0.3, 1);
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 2px 2px 10px 2px;
  background: transparent;
  color: var(--crs-ink);
  font-family: var(--crs-font-sans);
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}}
.tnum {{ font-variant-numeric: tabular-nums; }}
.mono {{ font-family: var(--crs-font-mono); font-variant-numeric: tabular-nums; }}
button:focus-visible, input:focus-visible, [tabindex]:focus-visible {{
  outline: 2px solid var(--crs-accent);
  outline-offset: 2px;
}}
.crs-card {{
  background: var(--crs-surface);
  border: 1px solid var(--crs-border);
  border-radius: 6px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}}
.crs-tip {{
  position: fixed;
  pointer-events: none;
  z-index: 9999;
  background: #0F172A;
  color: #F8FAFC;
  font-size: 11.5px;
  line-height: 1.42;
  padding: 7px 10px;
  border-radius: 4px;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.22);
  max-width: 270px;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 130ms var(--crs-ease), transform 130ms var(--crs-ease);
}}
.crs-tip.show {{ opacity: 1; transform: translateY(0); }}
.crs-tip strong {{ color: #FFFFFF; font-weight: 600; }}
.crs-tip .tip-sub {{ color: #CBD5E1; font-size: 10.5px; margin-top: 2px; }}
.crs-seg {{
  display: inline-flex;
  background: var(--crs-subtle);
  border: 1px solid var(--crs-border);
  border-radius: 5px;
  padding: 2px;
  gap: 2px;
  flex-wrap: wrap;
}}
.crs-seg button {{
  appearance: none;
  border: 0;
  background: transparent;
  color: var(--crs-ink-2);
  font-family: var(--crs-font-sans);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 3.5px;
  cursor: pointer;
  transition: background-color 140ms var(--crs-ease), color 140ms var(--crs-ease),
              box-shadow 140ms var(--crs-ease), transform 90ms ease;
  white-space: nowrap;
}}
.crs-seg button:hover {{ color: var(--crs-ink); background: rgba(255,255,255,0.65); }}
.crs-seg button:active {{ transform: scale(0.97); }}
.crs-seg button.active {{
  background: var(--crs-surface);
  color: var(--crs-accent);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}}
.crs-pill-tag {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 3px;
  border: 1px solid var(--crs-border);
  background: var(--crs-subtle);
  color: var(--crs-ink-2);
  white-space: nowrap;
}}
.crs-pill-tag.low {{
  background: var(--crs-low-bg); border-color: var(--crs-low-border); color: var(--crs-low);
}}
.crs-pill-tag.high {{
  background: var(--crs-high-bg); border-color: var(--crs-high-border); color: var(--crs-high);
}}
.crs-pill-tag.caution {{
  background: var(--crs-caution-bg);
  border-color: var(--crs-caution-border);
  color: var(--crs-caution);
}}
@keyframes crsRise {{
  from {{ opacity: 0; transform: translateY(8px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes crsBarIn {{
  from {{ transform: scaleX(0); }}
  to {{ transform: scaleX(1); }}
}}
@keyframes crsFade {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
.crs-anim-rise {{
  animation: crsRise 420ms var(--crs-ease) both;
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    animation-delay: 0ms !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }}
}}
"""


def build_stylesheet() -> str:
    """Return the complete token-driven CSS stylesheet for Credit Risk Studio."""
    # Inline clean SVG icons encoded strictly with percent-encoding so <style> never breaks
    def _icon_css(idx: int, path_d: str) -> str:
        raw_svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' "
            "viewBox='0 0 24 24' fill='none' stroke='#596577' stroke-width='1.85' "
            f"stroke-linecap='round' stroke-linejoin='round'>{path_d}</svg>"
        )
        raw_svg_active = raw_svg.replace("#596577", "#143A5E")
        enc = quote(raw_svg, safe=":/,='")
        enc_active = quote(raw_svg_active, safe=":/,='")
        return f"""
  [data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child({idx}) label::before,
  [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child({idx})::before {{
    content: "";
    width: 15px;
    height: 15px;
    flex-shrink: 0;
    margin-right: 9px;
    background-repeat: no-repeat;
    background-position: center;
    background-size: 15px 15px;
    background-image: url("data:image/svg+xml,{enc}");
    transition: transform 150ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  [data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child({idx}) label:hover::before,
  [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child({idx}):hover::before {{
    transform: translateX(1px);
  }}
  [data-testid="stSidebar"] div[role="radiogroup"]
    > div:nth-child({idx}) label[data-selected="true"]::before,
  [data-testid="stSidebar"] div[role="radiogroup"]
    > div:nth-child({idx})[data-selected="true"] label::before,
  [data-testid="stSidebar"] div[role="radiogroup"]
    > label:nth-child({idx}):has(input:checked)::before {{
    background-image: url("data:image/svg+xml,{enc_active}");
  }}"""

    nav_icons = "".join(
        [
            _icon_css(
                1,
                "<rect x='3' y='3' width='7' height='7' rx='1'/>"
                "<rect x='14' y='3' width='7' height='7' rx='1'/>"
                "<rect x='3' y='14' width='7' height='7' rx='1'/>"
                "<rect x='14' y='14' width='7' height='7' rx='1'/>",
            ),
            _icon_css(
                2,
                "<path d='M12 20V10'/><path d='M18 20V4'/><path d='M6 20v-4'/>",
            ),
            _icon_css(
                3,
                "<path d='M3 3v18h18'/><path d='m7 14 4-4 4 3 5-6'/>",
            ),
            _icon_css(
                4,
                "<circle cx='12' cy='12' r='3'/><path d='M12 2v3'/><path d='M12 19v3'/>"
                "<path d='m4.93 4.93 2.12 2.12'/><path d='m16.95 16.95 2.12 2.12'/>"
                "<path d='M2 12h3'/><path d='M19 12h3'/>",
            ),
            _icon_css(
                5,
                "<path d='M12 3v18'/><path d='M5 7h14'/><path d='m3 14 2-7 2 7a2 2 0 0 1-4 0Z'/>"
                "<path d='m17 14 2-7 2 7a2 2 0 0 1-4 0Z'/>",
            ),
            _icon_css(
                6,
                "<circle cx='12' cy='12' r='9'/><path d='M12 16v-4'/>"
                "<path d='M12 8h.01'/>",
            ),
        ]
    )

    raw_css = f"""
<style>
  :root {{
    --crs-canvas: {BG_CANVAS};
    --crs-surface: {BG_SURFACE};
    --crs-subtle: {BG_SUBTLE};
    --crs-sidebar: {BG_SIDEBAR};
    --crs-border: {BORDER_HAIRLINE};
    --crs-border-strong: {BORDER_STRONG};

    --crs-ink: {INK_PRIMARY};
    --crs-ink-2: {INK_SECONDARY};
    --crs-ink-muted: {INK_MUTED};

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

    --crs-font-sans: {FONT_SANS_CSS};
    --crs-font-mono: {FONT_MONO_CSS};

    --crs-r-xs: 2px;
    --crs-r-sm: 4px;
    --crs-r-md: 6px;
    --crs-r-lg: 8px;

    --crs-ease: cubic-bezier(0.22, 1, 0.36, 1);
    --crs-shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
    --crs-shadow-sm: 0 4px 14px rgba(15, 23, 42, 0.06);
  }}

  html, body, [class*="stApp"], .stMarkdown, button, input, select, textarea {{
    font-family: var(--crs-font-sans);
  }}

  .stApp {{
    background-color: var(--crs-canvas);
    color: var(--crs-ink);
  }}

  .block-container {{
    padding-top: 2.35rem !important;
    padding-bottom: 2.6rem !important;
    padding-left: clamp(1rem, 2.2vw, 2.15rem) !important;
    padding-right: clamp(1rem, 2.2vw, 2.15rem) !important;
    max-width: 1280px !important;
    width: 100%;
  }}

  /* Keep top Streamlit chrome sleek & unobtrusive without clipping scrolled tabs */
  header[data-testid="stHeader"] {{
    background-color: rgba(244, 246, 249, 0.90) !important;
    backdrop-filter: blur(8px);
    height: 2.55rem !important;
    border-bottom: 1px solid rgba(220, 226, 234, 0.65);
  }}
  [data-testid="stDecoration"] {{
    display: none !important;
  }}
  /* Hide clutter deploy button while preserving sidebar toggle & main menu */
  .stDeployButton, [data-testid="stAppDeployButton"] {{
    display: none !important;
  }}

  /* Add gentle composite-only page entrance choreography */
  @keyframes crsPageEnter {{
    from {{ opacity: 0; transform: translateY(7px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}
  @keyframes crsRuleDraw {{
    from {{ transform: scaleX(0); }}
    to {{ transform: scaleX(1); }}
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

  /* Respect user motion preferences universally */
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
      animation-duration: 0.01ms !important;
      animation-delay: 0ms !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }}
  }}

  /* Refined slimmer sidebar navigation rail */
  @media (min-width: 769px) {{
    section[data-testid="stSidebar"][aria-expanded="true"] {{
      width: 238px !important;
      min-width: 238px !important;
      max-width: 238px !important;
    }}
  }}
  section[data-testid="stSidebar"] {{
    background-color: var(--crs-sidebar);
    border-right: 1px solid var(--crs-border);
    box-sizing: border-box;
  }}
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    padding-left: 0.95rem !important;
    padding-right: 0.95rem !important;
    padding-top: 1.05rem !important;
    box-sizing: border-box;
  }}
  .crs-brand {{
    padding-bottom: 0.95rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--crs-border);
  }}
  .crs-brand-mark {{
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 4px;
  }}
  .crs-brand-square {{
    width: 24px;
    height: 24px;
    background: var(--crs-accent);
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 1px 3px rgba(20, 58, 94, 0.25);
  }}
  .crs-brand-name {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--crs-ink);
    letter-spacing: -0.02em;
    line-height: 1.2;
  }}
  .crs-brand-sub {{
    font-size: 0.74rem;
    color: var(--crs-ink-muted);
    line-height: 1.38;
    margin: 3px 0 0 33px;
  }}
  .crs-nav-label {{
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--crs-ink-muted);
    margin: 0.1rem 0 0.35rem 0.45rem;
  }}

  /* Sidebar radio nav items with crisp monochrome icons */
  [data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 2px;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
    padding: 8px 10px;
    border-radius: var(--crs-r-sm);
    border: 1px solid transparent;
    border-left: 2.5px solid transparent;
    transition: background-color 140ms var(--crs-ease), border-color 140ms var(--crs-ease),
                transform 120ms var(--crs-ease);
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
    border-left: 2.5px solid var(--crs-accent) !important;
  }}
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
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--crs-ink-2);
    margin: 0;
    line-height: 1.3;
    white-space: nowrap;
  }}
  [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
  [data-testid="stSidebar"] div[data-selected="true"] > label[data-testid="stRadioOption"] p {{
    color: var(--crs-accent) !important;
    font-weight: 600 !important;
  }}
  /* Fallback for BaseWeb-based radio builds */
  [data-testid="stSidebar"] label[data-baseweb="radio"] {{
    padding: 8px 10px;
    border-radius: var(--crs-r-sm);
    border: 1px solid transparent;
    border-left: 2.5px solid transparent;
    width: 100%;
    box-sizing: border-box;
  }}
  [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {{
    background-color: var(--crs-accent-soft) !important;
    border-color: #C7D4E4 !important;
    border-left: 2.5px solid var(--crs-accent) !important;
  }}
  [data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-of-type {{
    display: none !important;
  }}
  {nav_icons}

  .crs-sidebar-meta {{
    margin-top: 1.25rem;
    padding: 0.85rem 0.85rem 0.78rem 0.85rem;
    background: var(--crs-canvas);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    font-size: 0.73rem;
    color: var(--crs-ink-muted);
    line-height: 1.5;
  }}
  .crs-sidebar-meta-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-weight: 600;
    color: var(--crs-ink-2);
    font-size: 0.74rem;
    padding-bottom: 0.45rem;
    margin-bottom: 0.4rem;
    border-bottom: 1px solid var(--crs-border);
  }}
  .crs-verified-chip {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.69rem;
    font-weight: 600;
    color: var(--crs-low);
    background: var(--crs-low-bg);
    border: 1px solid var(--crs-low-border);
    border-radius: 3px;
    padding: 1px 6px;
  }}
  .crs-verified-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--crs-low);
  }}
  .crs-sidebar-meta-row {{
    display: flex;
    justify-content: space-between;
    gap: 6px;
    padding: 2px 0;
  }}
  .crs-sidebar-meta-val {{
    font-family: var(--crs-font-mono);
    font-size: 0.70rem;
    color: var(--crs-ink);
    font-variant-numeric: tabular-nums;
    text-align: right;
  }}

  /* Editorial Light-Ground Page Header with rule-draw entrance */
  .crs-page-header {{
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 20px;
    padding-bottom: 0.95rem;
    margin-bottom: 1.15rem;
    animation: crsPageEnter 340ms var(--crs-ease) both;
  }}
  .crs-page-header::after {{
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 1px;
    background: var(--crs-border-strong);
    transform-origin: left center;
    animation: crsRuleDraw 520ms var(--crs-ease) both;
  }}
  .crs-page-title {{
    font-size: clamp(1.38rem, 2.2vw, 1.72rem);
    font-weight: 600;
    color: var(--crs-ink);
    letter-spacing: -0.025em;
    line-height: 1.18;
    margin: 0 0 0.3rem 0;
  }}
  .crs-page-subtitle {{
    font-size: 0.90rem;
    color: var(--crs-ink-2);
    line-height: 1.48;
    margin: 0;
    max-width: 70ch;
  }}
  .crs-header-meta {{
    text-align: right;
    flex-shrink: 0;
    font-size: 0.75rem;
    color: var(--crs-ink-muted);
    line-height: 1.4;
    padding: 0.38rem 0.65rem;
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-sm);
  }}
  .crs-header-meta strong {{
    display: block;
    font-family: var(--crs-font-mono);
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--crs-accent);
  }}

  /* Section Headings */
  .crs-section-head {{
    margin: 1.45rem 0 0.65rem 0;
    animation: crsPageEnter 320ms var(--crs-ease) both;
  }}
  .crs-section-head h2, .crs-section-head h3 {{
    font-size: 1.04rem;
    font-weight: 600;
    color: var(--crs-ink);
    letter-spacing: -0.012em;
    margin: 0 0 0.16rem 0;
    line-height: 1.28;
  }}
  .crs-section-head p {{
    font-size: 0.83rem;
    color: var(--crs-ink-muted);
    margin: 0;
    line-height: 1.45;
    max-width: 78ch;
  }}

  /* Equal-height Hairline-Divided Metric Ledger */
  .crs-ledger {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    box-shadow: var(--crs-shadow-xs);
    margin: 0 0 1.2rem 0;
    overflow: hidden;
    animation: crsPageEnter 360ms var(--crs-ease) both;
  }}
  .crs-ledger-3 {{
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }}
  .crs-ledger-cell {{
    padding: 0.92rem 1.08rem;
    border-right: 1px solid var(--crs-border);
    min-width: 0;
    transition: background-color 140ms var(--crs-ease);
  }}
  .crs-ledger-cell:hover {{
    background: #F9FBFD;
  }}
  .crs-ledger-cell:last-child {{
    border-right: none;
  }}
  .crs-ledger-label {{
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--crs-ink-muted);
    margin-bottom: 0.25rem;
    line-height: 1.28;
  }}
  .crs-ledger-value {{
    font-size: clamp(1.18rem, 1.65vw, 1.42rem);
    font-weight: 600;
    color: var(--crs-ink);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.18;
    white-space: nowrap;
  }}
  .crs-ledger-note {{
    font-size: 0.74rem;
    color: var(--crs-ink-muted);
    margin-top: 0.24rem;
    line-height: 1.32;
  }}

  /* Surface Panels with equal-height flex support */
  .crs-panel {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: var(--crs-shadow-xs);
    height: 100%;
    box-sizing: border-box;
  }}
  .crs-panel-subtle {{
    background: var(--crs-subtle);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 0.82rem 1.05rem;
    margin-bottom: 0.85rem;
  }}
  .crs-panel-title {{
    font-size: 0.89rem;
    font-weight: 600;
    color: var(--crs-ink);
    margin: 0 0 0.48rem 0;
  }}
  .crs-prose {{
    font-size: 0.89rem;
    color: var(--crs-ink-2);
    line-height: 1.58;
    max-width: 72ch;
    margin: 0 0 0.58rem 0;
  }}
  .crs-list {{
    margin: 0.2rem 0 0 0;
    padding-left: 1.12rem;
    font-size: 0.85rem;
    color: var(--crs-ink-2);
    line-height: 1.58;
  }}
  .crs-list li {{
    margin-bottom: 0.26rem;
  }}

  /* Equal-height side-by-side grid inside custom HTML */
  .crs-two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    align-items: stretch;
    margin: 0.5rem 0 1rem 0;
  }}

  /* Callout Banners */
  .crs-callout {{
    padding: 0.78rem 1rem;
    border-radius: var(--crs-r-sm);
    border: 1px solid var(--crs-border);
    border-left: 3px solid var(--crs-accent);
    background: var(--crs-surface);
    font-size: 0.83rem;
    line-height: 1.48;
    color: var(--crs-ink-2);
    margin: 0.6rem 0 1.05rem 0;
  }}
  .crs-callout strong {{
    color: var(--crs-ink);
    font-weight: 600;
  }}
  .crs-callout-caution {{
    background: var(--crs-caution-bg);
    border-color: var(--crs-caution-border);
    border-left-color: var(--crs-caution);
    color: #4A3006;
  }}
  .crs-callout-caution strong {{ color: #382304; }}
  .crs-callout-low {{
    background: var(--crs-low-bg);
    border-color: var(--crs-low-border);
    border-left-color: var(--crs-low);
    color: #133E2F;
  }}
  .crs-callout-high {{
    background: var(--crs-high-bg);
    border-color: var(--crs-high-border);
    border-left-color: var(--crs-high);
    color: #601E16;
  }}

  /* Semantic Status Pill */
  .crs-pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-size: 0.74rem;
    font-weight: 600;
    line-height: 1.3;
    border: 1px solid var(--crs-border);
    background: var(--crs-subtle);
    color: var(--crs-ink-2);
    white-space: nowrap;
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

  /* Analytical Prediction Report Summary Header */
  .crs-report-shell {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border-strong);
    border-radius: var(--crs-r-md);
    padding: 1.2rem 1.35rem;
    margin: 0.65rem 0 0.9rem 0;
    box-shadow: var(--crs-shadow-sm);
    animation: crsPageEnter 380ms var(--crs-ease) both;
  }}
  .crs-report-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
    flex-wrap: wrap;
  }}
  .crs-prob-label {{
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--crs-ink-muted);
    margin-bottom: 0.2rem;
  }}
  .crs-prob-value {{
    font-size: clamp(2rem, 3vw, 2.55rem);
    font-weight: 600;
    line-height: 1.08;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    color: var(--crs-ink);
  }}
  .crs-prob-sub {{
    font-size: 0.79rem;
    color: var(--crs-ink-muted);
    margin-top: 0.22rem;
  }}
  .crs-report-class {{
    min-width: 220px;
    max-width: 390px;
  }}
  .crs-report-class-note {{
    font-size: 0.81rem;
    color: var(--crs-ink-2);
    line-height: 1.45;
    margin-top: 0.4rem;
  }}

  /* Tight, zero-clipping responsive Semantic HTML Tables */
  .crs-table-wrap {{
    width: 100%;
    overflow-x: auto;
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    box-shadow: var(--crs-shadow-xs);
    margin: 0 0 0.35rem 0;
  }}
  .crs-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.79rem;
    line-height: 1.38;
    color: var(--crs-ink);
    margin: 0 !important;
    border: none !important;
  }}
  .crs-table th {{
    text-align: left;
    font-weight: 600;
    font-size: 0.73rem;
    color: var(--crs-ink-2);
    background: var(--crs-subtle);
    padding: 0.52rem 0.62rem;
    border: none !important;
    border-bottom: 1px solid var(--crs-border-strong) !important;
    white-space: nowrap;
  }}
  .crs-table th.num, .crs-table td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .crs-table td {{
    padding: 0.48rem 0.62rem;
    border: none !important;
    border-bottom: 1px solid var(--crs-border) !important;
    color: var(--crs-ink-2);
    vertical-align: middle;
  }}
  .crs-table tbody tr:last-child td {{
    border-bottom: none !important;
  }}
  .crs-table tbody tr {{
    transition: background-color 110ms ease;
  }}
  .crs-table tbody tr:hover td {{
    background: #F5F8FC;
  }}
  .crs-table td.strong {{
    color: var(--crs-ink);
    font-weight: 500;
  }}
  .crs-table td.nowrap {{
    white-space: nowrap;
  }}
  .crs-table td.mono {{
    font-family: var(--crs-font-mono);
    font-size: 0.74rem;
    color: var(--crs-ink);
  }}
  .crs-table-caption {{
    font-size: 0.75rem;
    color: var(--crs-ink-muted);
    margin: 0.3rem 0 0.9rem 0;
    line-height: 1.44;
  }}

  /* Process Flow Strip (5-column single row on desktop — no orphan card!) */
  .crs-flow {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 0.35rem 0 1.1rem 0;
  }}
  .crs-flow-step {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-top: 2px solid var(--crs-accent);
    border-radius: var(--crs-r-sm);
    padding: 0.72rem 0.78rem;
  }}
  .crs-flow-idx {{
    font-family: var(--crs-font-mono);
    font-size: 0.70rem;
    color: var(--crs-accent);
    font-weight: 500;
    margin-bottom: 0.22rem;
  }}
  .crs-flow-title {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--crs-ink);
    margin-bottom: 0.18rem;
  }}
  .crs-flow-desc {{
    font-size: 0.74rem;
    color: var(--crs-ink-muted);
    line-height: 1.38;
  }}

  /* Native Streamlit widget refinement */
  .stButton > button[kind="primary"],
  .stFormSubmitButton > button[kind="primary"] {{
    background-color: var(--crs-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--crs-accent) !important;
    border-radius: var(--crs-r-sm) !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.5rem 1.18rem !important;
    transition: background-color 140ms var(--crs-ease), border-color 140ms var(--crs-ease),
                transform 90ms ease, box-shadow 140ms var(--crs-ease) !important;
  }}
  .stButton > button[kind="primary"]:hover,
  .stFormSubmitButton > button[kind="primary"]:hover {{
    background-color: var(--crs-accent-hover) !important;
    border-color: var(--crs-accent-hover) !important;
    box-shadow: 0 3px 10px rgba(20, 58, 94, 0.22) !important;
    transform: translateY(-1px);
  }}
  .stButton > button[kind="primary"]:active,
  .stFormSubmitButton > button[kind="primary"]:active {{
    transform: translateY(0) scale(0.985);
  }}
  .stButton > button[kind="secondary"] {{
    background-color: var(--crs-surface) !important;
    color: var(--crs-ink) !important;
    border: 1px solid var(--crs-border-strong) !important;
    border-radius: var(--crs-r-sm) !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
  }}
  .stButton > button[kind="secondary"]:hover {{
    background-color: var(--crs-subtle) !important;
  }}

  /* Clean input field contrast (avoid washed-out grey unfocused widgets) */
  div[data-testid="stNumberInput"] input,
  div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
    background-color: var(--crs-surface) !important;
    color: var(--crs-ink) !important;
    border: 1px solid var(--crs-border-strong) !important;
    border-radius: var(--crs-r-sm) !important;
  }}
  div[data-testid="stNumberInput"] input:focus,
  div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {{
    border-color: var(--crs-accent) !important;
    box-shadow: 0 0 0 2px rgba(20, 58, 94, 0.14) !important;
  }}
  div[data-testid="stNumberInput"] button {{
    background-color: var(--crs-subtle) !important;
    color: var(--crs-ink) !important;
    border-color: var(--crs-border) !important;
  }}

  /* Clean Form Card & Non-Overflowing Tabs */
  div[data-testid="stForm"] {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border);
    border-radius: var(--crs-r-md);
    padding: 1.05rem 1.2rem;
    box-shadow: var(--crs-shadow-xs);
  }}
  div[data-baseweb="tab-list"] {{
    gap: 2px !important;
    overflow-x: auto;
    scrollbar-width: none;
    scroll-margin-top: 3.5rem;
  }}
  div[data-baseweb="tab-list"]::-webkit-scrollbar {{
    display: none;
  }}
  button[data-baseweb="tab"] {{
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: var(--crs-ink-muted) !important;
    padding: 0.5rem 0.72rem !important;
    white-space: nowrap !important;
    transition: color 130ms ease !important;
  }}
  button[data-baseweb="tab"]:hover {{
    color: var(--crs-ink) !important;
  }}
  button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--crs-accent) !important;
    font-weight: 600 !important;
  }}
  div[data-baseweb="tab-highlight"] {{
    background-color: var(--crs-accent) !important;
    height: 2px !important;
  }}
  div[data-baseweb="tab-panel"] {{
    animation: crsPageEnter 240ms var(--crs-ease) both;
    padding-top: 0.85rem !important;
  }}

  /* Seamless iframe widget spacing (zero boxed borders / scrollbars) */
  iframe[title*="streamlit"],
  iframe[data-testid="stIFrame"],
  div[data-testid="stIFrame"] iframe {{
    border: none !important;
    display: block;
    width: 100% !important;
    background: transparent !important;
  }}

  /* Mobile horizontal-scroll hint for wide semantic tables */
  .crs-table-scroll-hint {{
    display: none;
    font-size: 0.72rem;
    color: var(--crs-ink-muted);
    margin: 0.2rem 0 0.25rem 0;
  }}

  /* Expander polish */
  details[data-testid="stExpander"] {{
    background: var(--crs-surface);
    border: 1px solid var(--crs-border) !important;
    border-radius: var(--crs-r-md) !important;
    box-shadow: var(--crs-shadow-xs);
  }}

  /* Footer */
  .crs-footer {{
    margin-top: 2.2rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--crs-border);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.75rem;
    color: var(--crs-ink-muted);
    line-height: 1.48;
  }}

  .crs-chart-note {{
    font-size: 0.76rem;
    color: var(--crs-ink-muted);
    margin: 0.25rem 0 0.8rem 0;
    line-height: 1.44;
  }}

  /* Responsive breakpoints */
  @media (max-width: 900px) {{
    .crs-ledger {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .crs-ledger-cell:nth-child(2) {{ border-right: none; }}
    .crs-ledger-cell:nth-child(1),
    .crs-ledger-cell:nth-child(2) {{ border-bottom: 1px solid var(--crs-border); }}
    .crs-two-col {{
      grid-template-columns: 1fr;
    }}
    .crs-flow {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .crs-page-header {{
      flex-direction: column;
      align-items: flex-start;
      gap: 8px;
    }}
    .crs-header-meta {{ text-align: left; }}
  }}

  @media (max-width: 640px) {{
    .block-container {{
      padding-top: 2.8rem !important;
      padding-left: 0.75rem !important;
      padding-right: 0.75rem !important;
    }}
    .crs-ledger, .crs-ledger-3 {{
      grid-template-columns: 1fr;
    }}
    .crs-ledger-cell {{
      border-right: none !important;
      border-bottom: 1px solid var(--crs-border);
      padding: 0.75rem 0.95rem;
    }}
    .crs-ledger-cell:last-child {{ border-bottom: none; }}
    .crs-flow {{ grid-template-columns: 1fr; }}
    .crs-report-shell {{ padding: 0.95rem 1rem; }}
    div[data-testid="stForm"] {{ padding: 0.85rem 0.9rem; }}
    .crs-table-scroll-hint {{ display: block; }}
    button[data-baseweb="tab"] {{
      font-size: 0.78rem !important;
      padding: 0.45rem 0.56rem !important;
    }}
  }}
</style>
"""
    compact = "\n".join(line.strip() for line in raw_css.splitlines() if line.strip())
    return compact
