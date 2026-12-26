# Credit Risk Studio — Design System Documentation

**Application:** `CodeAlpha_CreditScoringModel` (`app.py` + `src/app/`)  
**Theme Strategy:** Single refined light theme (cool archival neutral canvas, institutional Prussian slate-blue accent, restrained semantic risk colors).  
**Source of Truth:** [design_tokens.py](../src/app/design_tokens.py) and [.streamlit/config.toml](../.streamlit/config.toml).

---

## 1. Design Direction & Rationale

Credit risk analysis benefits from **calm quantitative clarity** rather than decorative SaaS dashboards. The design language takes inspiration from institutional credit-research memoranda:

- **Flat architectural surfaces** separated by `1px` hairline rules instead of nested drop-shadow cards.
- **No dark hero slabs**, no neon accents, no glassmorphism, no emoji navigation, no glowing borders, and no synthetic "live" counters.
- **Consistent data typography** using `IBM Plex Sans` (with system sans-serif fallbacks) and `tabular-nums` for aligned numeric comparison across ledgers, tables, and charts.
- **Honest separation of probability vs. classification** so users visually distinguish a continuous risk estimate from the threshold-dependent binary label (`t* = 0.29`).

---

## 2. Three-Layer Token Architecture

### Layer 1 & 2 — Color Tokens (WCAG 2.2 AA Contrast Verified)

| Token | Value | Role | Notes / Contrast |
| --- | --- | --- | --- |
| `--crs-canvas` | `#F4F6F9` | Page background | Quiet cool archival neutral |
| `--crs-surface` | `#FFFFFF` | Elevated sheets, tables, forms, charts | Crisp reading plane |
| `--crs-subtle` | `#EDF1F5` | Table headers, secondary callouts | Tonal separation without heavy borders |
| `--crs-border` | `#DCE2EA` | Hairline rules & grid dividers | Primary structural divider |
| `--crs-border-strong` | `#B8C3D1` | Header rule, table header underline | Higher emphasis rule |
| `--crs-ink` | `#0F172A` | Headings & primary figures | `> 17:1` on `#FFFFFF` |
| `--crs-ink-2` | `#3B4758` | Body prose & table cells | `> 9:1` on `#FFFFFF` |
| `--crs-ink-muted` | `#596577` | Captions, axis labels, helper text | `> 5.8:1` on `#FFFFFF` (AA pass) |
| `--crs-accent` | `#143A5E` | Primary actions, active nav, model curves | Deep quantitative slate-navy (`> 11:1`) |
| `--crs-accent-hover` | `#0D2842` | Primary button hover state | Clear interaction cue |
| `--crs-accent-soft` | `#EBF1F7` | Active navigation rail fill | Restrained selection state |
| `--crs-accent-2` | `#246E7D` | Secondary comparison chart series | Steel teal, distinct from navy |
| `--crs-low` / `-bg` / `-border` | `#185C45` / `#E8F4EF` / `#B4D8C8` | Lower estimated risk & positive buckets | Muted forest green |
| `--crs-high` / `-bg` / `-border` | `#A03025` / `#FBEEEC` / `#E6BCB6` | Higher estimated risk, FPR, validation errors | Restrained oxblood/terracotta |
| `--crs-caution` / `-bg` / `-border` | `#82550A` / `#FBF4E4` / `#E7D1A2` | Scope notices, small-sample flags | Muted ochre |

### Typography Scale

- **Primary font:** `IBM Plex Sans`, system sans fallbacks (`-apple-system`, `Segoe UI`, `Roboto`, `Arial`).
- **Monospace font (sparingly for artifact IDs/field names):** `IBM Plex Mono`, `Consolas`, `Liberation Mono`.
- **Page title:** `1.65rem` (`26.4px`), weight `600`, tracking `-0.02em`, line-height `1.2`.
- **Section heading:** `1.08rem` (`17.3px`), weight `600`, tracking `-0.01em`.
- **Body prose:** `0.91rem` (`14.6px`), line-height `1.6`, max measure `72ch`.
- **Helper/caption text:** `0.78–0.81rem`, `--crs-ink-muted`.
- **Ledger figures:** `1.42rem`, weight `600`, `tabular-nums`, `nowrap`.
- **Assessment probability readout:** `2.35rem`, weight `600`, `tabular-nums`.

### Spacing, Radius & Elevation

- **Spacing scale:** `4px` base unit (`4, 8, 12, 16, 24, 32, 48px`).
- **Border radius:** `2px` status pills, `4px` buttons/callouts/flow steps, `6px` panels/tables/ledgers.
- **Shadow:** `--crs-shadow-xs: 0 1px 2px rgba(18, 24, 33, 0.04)` (whisper-quiet; structure relies primarily on hairline borders).

---

## 3. Reusable Component Primitives (`src/app/ui_components.py`)

| Component | Purpose |
| --- | --- |
| `render_sidebar_brand()` | Minimal inline geometric SVG mark + wordmark |
| `render_sidebar_model_meta()` | Quiet key-value frozen model summary in rail footer |
| `render_page_header()` | Light-ground editorial header with right-aligned release metadata |
| `render_section_heading()` | Consistent `h2` + optional contextual subtitle |
| `render_metric_ledger()` | Hairline-divided 3- or 4-column numeric strip (replaces SaaS card grids) |
| `render_callout()` | Left-accented notice (`neutral`, `caution`, `low`, `high`) with `role="note"` |
| `render_panel()` | Clean elevated or subtle surface sheet |
| `render_process_flow()` | Chronological 5-step pipeline strip (real sequence only) |
| `render_data_table()` | Semantic HTML `<table>` inside `overflow-x: auto` wrapper, right-aligned `tabular-nums` |
| `render_status_pill()` | Subtle `2px`-radius semantic badge (risk label, outcome bucket, sample flag) |
| `render_footer()` | Hairline footer with UCI CC BY 4.0 attribution and privacy note |

All dynamic strings are escaped with `html.escape()` before rendering.

---

## 4. Visualization Standards (`src/app/interactive_widgets.py` & `src/app/interactive_analytics.py`)

Every interactive SVG/HTML widget shares `shared_widget_base_css()` from `design_tokens.py`, uses zero external JavaScript or font CDN calls (clean system fallback offline), escapes all strings safely via `safe_json_for_script()` and `esc()`, and renders inside auto-sizing `st.iframe(..., width="stretch", height="content")` containers so responsive layouts never clip vertically on desktop, tablet, or mobile:

1. **Probability gauge:** Low/high semantic bands separated by frozen `t* = 29%` marker; probability readout sits clearly below the needle hub so the needle never intersects text.
2. **Saabas local drivers:** Diverging bars and reconciled step-waterfall views with an explicit `"Other features"` residual bar so `Root prior + sum(all bars) == Final estimate`.
3. **Threshold trade-off explorer:** Interactive read-only validation sweep deriving `n_neg` / `n_pos` dynamically from confusion counts (zero hardcoded totals).
4. **Baseline vs. optimized & ablation:** Dot plots clearly disclose zoomed axes; the `Feature ablation` bar chart starts at `0.00` to avoid distorting bar proportions.
5. **Individual & grouped permutation importance:** Horizontal bars with ±1 SD error bars highlighting top drivers and sibling masking.
6. **Subgroup fairness panels:** Dynamic y/x scaling (`maxPct` accommodates upper 95% Wilson CI bounds without clipping), clean tick intervals, dynamic metric-specific subtitles, and a synchronized native Streamlit `Test / Validation` selector shared by both chart and table.

*(Static Phase 07 locked Matplotlib diagnostic PNGs remain displayed inside tabbed views on Model Insights.)*

---

## 5. Responsive Breakpoints & Accessibility

- **Desktop (`> 960px`):** 4-column metric ledger, 5-step workflow strip, asymmetric 2-column editorial grids, sidebar rail expanded.
- **Tablet (`≤ 960px`):** Metric ledger reflows to 2×2 (3-col ledger preserved), flow strip to 2 columns, header stacks left-aligned.
- **Mobile (`≤ 640px`):** Single-column metric ledger and flow strip, tightened container padding (`0.85rem`), tables scroll horizontally inside `.crs-table-wrap` without overflowing the page.
- **Accessibility:**
  - Visible `2px solid #163A5F` `:focus-visible` outlines with `2px` offset.
  - `@media (prefers-reduced-motion: reduce)` disables transitions for motion-sensitive users.
  - Color is never the sole indicator of risk or sample status (paired with text labels, symbols like `*`, and numeric values).
  - Real semantic HTML headings (`<h1>`, `<h2>`), `<table scope="col">`, and `role="note"` callouts.
  - All `st.radio` / `st.selectbox` controls preserve accessible labels even when visually collapsed.

---

## 6. Information Architecture (6 Pages)

1. **Overview** — Identity, scope notice, locked test ledger, purpose, system spec table, 5-step pipeline, and direct CTA to Credit Assessment.
2. **Credit Assessment** — Guided 5-tab workflow (`Credit profile`, `Repayment history`, `Statement balances`, `Previous payments`, `Review inputs`) + strict validation + Analytical Risk Report.
3. **Model Insights** — Metrics with 95% CIs, read-only threshold explorer, optimization dumbbell chart, calibration comparison, Phase 07 locked figures, and hyperparameters.
4. **Explainability** — Grouped families, top individual features, anonymized validation case selector (`LC-01`..`LC-06`), and live session explanation.
5. **Fairness & Responsible AI** — Unfavorable findings surfaced transparently, disparity summary, attribute explorer with Wilson CIs, appropriate/prohibited uses, and glossary.
6. **About the Project** — Provenance, privacy/security posture, attribution & license separation (MIT code / CC BY 4.0 data), and repository deliverable map.
