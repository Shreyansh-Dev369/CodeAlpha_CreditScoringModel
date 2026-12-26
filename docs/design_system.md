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
| `--crs-canvas` | `#F4F5F7` | Page background | Quiet cool archival neutral |
| `--crs-surface` | `#FFFFFF` | Elevated sheets, tables, forms, charts | Crisp reading plane |
| `--crs-subtle` | `#ECEFF3` | Table headers, secondary callouts | Tonal separation without heavy borders |
| `--crs-border` | `#DCE1E7` | Hairline rules & grid dividers | Primary structural divider |
| `--crs-border-strong` | `#B7C0CC` | Header rule, table header underline | Higher emphasis rule |
| `--crs-ink` | `#121821` | Headings & primary figures | `> 16:1` on `#FFFFFF` |
| `--crs-ink-2` | `#434D5B` | Body prose & table cells | `> 7.8:1` on `#FFFFFF` |
| `--crs-ink-muted` | `#5E6877` | Captions, axis labels, helper text | `> 5.2:1` on `#FFFFFF` (AA pass) |
| `--crs-accent` | `#163A5F` | Primary actions, active nav, model curves | Deep quantitative slate-navy (`> 11:1`) |
| `--crs-accent-hover` | `#0E2740` | Primary button hover state | Clear interaction cue |
| `--crs-accent-soft` | `#EBF0F6` | Active navigation rail fill | Restrained selection state |
| `--crs-accent-2` | `#2B6B7A` | Secondary comparison chart series | Steel teal, distinct from navy |
| `--crs-low` / `-bg` / `-border` | `#1D5E47` / `#E9F4EF` / `#B6D8C9` | Lower estimated risk & positive buckets | Muted forest green |
| `--crs-high` / `-bg` / `-border` | `#9E3326` / `#FAECEB` / `#E3BCB7` | Higher estimated risk, FPR, validation errors | Restrained oxblood/terracotta |
| `--crs-caution` / `-bg` / `-border` | `#7D530E` / `#FAF3E3` / `#E5D2A7` | Scope notices, small-sample flags | Muted ochre |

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

## 4. Visualization Standards (`src/app/charts.py`)

Every chart shares `CHART_TOKENS` from `design_tokens.py` (`#FFFFFF` background, `#E5E9EF` gridlines, zero top/right spines, `dpi=160`, sentence-case titles, explicit axis units, legends below charts where needed):

1. **Probability gauge:** Low/high semantic bands separated by dashed frozen `t* = 29%` line and exact estimate dot marker.
2. **Saabas local drivers:** Plain-language labels with entered feature value, diverging terracotta/forest bars, percentage-point scale, and direct numeric labels.
3. **Threshold trade-off explorer:** Interactive read-only validation curve (Precision, Recall, F1 vs. `t`) comparing frozen `t*` against an inspected cutoff.
4. **Baseline vs. optimized dumbbell plot:** ROC-AUC and PR-AUC gains from Phase 05 to Phase 06.
5. **Individual & grouped permutation importance:** Horizontal bars with ±1 SD error bars highlighting top drivers and sibling masking.
6. **Subgroup fairness panels:** Two-panel Observed vs. Predicted rates and FPR vs. Recall with exact **95% Wilson CI** whiskers and small-sample `*` markers.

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
