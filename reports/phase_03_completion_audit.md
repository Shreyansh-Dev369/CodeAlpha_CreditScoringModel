# Phase 03 — Completion Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** 03 — Exploratory Data Analysis, Statistical Investigation & Insight Documentation  
**Completion Date:** 2026-12-25  
**Ready for User Review & Approval:** **YES** *(stopped before Phase 04; no modeling performed)*

---

## 1. Completion Checklist

- [x] Previous phases audited (`reports/phase_03_pre_eda_audit.md`).
- [x] Correct UCI dataset loaded (ID `350`, DOI `10.24432/C55S3H`, CC BY 4.0).
- [x] Original raw CSV and validated processed CSV preserved bit-for-bit (SHA-256 verified unchanged).
- [x] Schema and complete 25-column feature dictionary verified against actual data.
- [x] Target distribution and majority-class baseline calculated (`23,364` non-default / `6,636` default; `3.52 : 1`).
- [x] Univariate analysis completed for numerical features, all 6 `PAY_*` features, and audit-only demographics.
- [x] Bivariate analysis completed for `LIMIT_BAL`, `PAY_*`, delayed-month counts, `BILL_AMT*`, and `PAY_AMT*`.
- [x] Multivariate, correlation (Pearson & Spearman), lagged billing-payment, and chronological (`Apr` → `Sep 2005`) analyses completed.
- [x] Systematic IQR (1.5×) outlier investigation completed (zero rows removed or modified).
- [x] Separate fairness & demographic exploration completed (demographics strictly excluded from primary feature set).
- [x] Selective, assumption-checked statistical tests run (`12` tests, Holm–Bonferroni adjusted, effect sizes reported).
- [x] `11` future feature engineering candidates documented (NOT created in the dataset).
- [x] `21` high-resolution (180 DPI) Matplotlib/Seaborn figures generated from actual data and visually inspected.
- [x] `notebooks/03_exploratory_data_analysis.ipynb` (`31` cells) executed end-to-end in a fresh kernel with zero cell errors.
- [x] All required Markdown reports, CSVs, and JSON summary generated.
- [x] All Phase 02 + Phase 03 tests pass (`27 passed`), Ruff passes (`All checks passed!`), Mypy passes (`0` issues in `13` files).
- [x] Zero model training, tuning, splitting, scaling, encoding, resampling, or deployment performed.
- [x] Zero unauthorized modifications made to Phase 0 / Phase 01 / Phase 02 files.

---

## 2. Files Created in Phase 03

### Code & Tests
- `src/eda/__init__.py`
- `src/eda/analysis.py` (pure statistical, dictionary, correlation, monthly, fairness-proxy, hypothesis-testing, and FE-candidate functions)
- `src/eda/plots.py` (21 publication-quality charts across 6 subdirectories)
- `src/eda/pipeline.py` (verified loader + end-to-end CSV/JSON/figure orchestrator)
- `tests/test_eda_phase03.py` (9 offline fixture-based tests verifying calculations, separation, Holm–Bonferroni, CI bounds, chronological mapping, and non-mutating full export)

### Reports & Numerical Deliverables
- `reports/phase_03_pre_eda_audit.md`
- `reports/phase_03_eda_report.md`
- `reports/phase_03_feature_analysis.md`
- `reports/phase_03_fairness_exploration.md`
- `reports/phase_03_key_findings.md`
- `reports/phase_03_completion_audit.md` *(this file)*
- `reports/phase_03_descriptive_statistics.csv`
- `reports/phase_03_target_analysis.csv`
- `reports/phase_03_correlation_matrix.csv` *(Spearman rank matrix across continuous monetary, ordinal `PAY_*`, and target)*
- `reports/phase_03_outlier_analysis.csv`
- `reports/phase_03_default_rates_by_group.csv`
- `reports/metrics/phase_03_feature_dictionary.csv`
- `reports/metrics/phase_03_pay_status_frequencies.csv`
- `reports/metrics/phase_03_bivariate_numerical.csv`
- `reports/metrics/phase_03_monthly_patterns.csv`
- `reports/metrics/phase_03_pearson_correlation.csv`
- `reports/metrics/phase_03_statistical_tests.csv`
- `reports/metrics/phase_03_feature_engineering_candidates.csv`
- `reports/metrics/phase_03_eda_summary.json`

### Notebook
- `notebooks/03_exploratory_data_analysis.ipynb` (`31` cells, `16` executed code cells + `15` markdown cells, all executed cleanly with embedded outputs & plots)

### Figures (`reports/figures/phase_03/`, 21 PNGs, min size `64,454` bytes)
- `target/`: `target_class_counts.png`, `target_class_percentages.png`
- `univariate/`: `limit_bal_distribution.png`, `age_distribution_audit.png`, `bill_amt_distributions_signed_log.png`, `pay_amt_distributions_log.png`, `pay_status_distributions.png`, `demographics_distributions_audit.png`
- `bivariate/`: `limit_bal_vs_default.png`, `pay_status_vs_default.png`, `delayed_months_vs_default.png`, `bill_amt_vs_default.png`, `pay_amt_vs_default.png`
- `multivariate/`: `pearson_correlation_heatmap.png`, `spearman_correlation_heatmap.png`, `monthly_chronological_trends.png`, `financial_behavior_relationships.png`
- `outliers/`: `monetary_boxplots_outliers.png`, `bill_amt_edge_cases.png`
- `fairness/`: `fairness_default_rates_by_demographics.png`, `fairness_financial_proxies.png`

---

## 3. Environment Dependency Changes

Installed **into the project-local `.venv` on drive `D:` only** (with `PIP_CACHE_DIR`, `TMP`, and `TEMP` redirected inside `.pip_cache/` and `.tmp/` so drive `C:` remained unaffected):
- Declared runtime dependencies previously missing from `.venv`: `scipy==1.18.1`, `seaborn==0.13.2` (already listed in `requirements.txt` and `pyproject.toml`).
- Notebook execution tools (for validating `.ipynb` execution): `nbformat`, `nbclient`, `ipykernel` (and transitive Jupyter/IPython deps).
- `requirements.txt` and `pyproject.toml` were **not** modified.

---

## 4. Validation & Test Execution Summary

| Command / Check | Result | Details |
| --- | --- | --- |
| `python -m src.eda.pipeline` | **PASS** | `rows=30,000`, `cols=25`, `figures=21`, `csvs=12`, JSON summary saved. |
| `nbclient` execution of `notebooks/03_exploratory_data_analysis.ipynb` | **PASS** | `31` cells executed in fresh kernel; `0` error outputs. |
| `pytest --basetemp=.tmp/pytest` | **PASS** | `27 passed, 6 warnings in 12.28s` (`18` Phase 02 + `9` Phase 03 tests). All 6 warnings are upstream deprecations inside `seaborn 0.13.2` on `matplotlib 3.11.2`. |
| `ruff check .` | **PASS** | `All checks passed!` (`0` errors). |
| `mypy src tests` | **PASS** | `Success: no issues found in 13 source files`. |
| Raw CSV SHA-256 preservation | **PASS** | Matches `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0`. |
| Processed CSV SHA-256 preservation | **PASS** | Matches `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997`. |
| Visual inspection of generated figures | **PASS** | Caught and fixed 6 defects on first visual QA pass (see Section 5). |

---

## 5. Problems Encountered & Resolved

1. **Swapped boxplot median labels (`limit_bal_vs_default.png`):** Seaborn ordered `"1: Default"` before `"0: No Default"` because class `1` appeared first in the DataFrame, causing the label loop to annotate `150k` over `1: Default` and `90k` over `0: No Default`. Fixed by enforcing explicit `order=["0: No Default", "1: Default"]` and `hue_order`, then re-verified visually.
2. **Clipped captions on narrower figures (`target_class_counts.png`, `target_class_percentages.png`):** Fixed via dynamic `textwrap.fill()` scaling with figure width and increased bottom padding; re-verified visually.
3. **Duplicate rounded ticks on `pay_amt_vs_default.png`:** Custom `k`-formatter rounded `1,000–2,400` NT$ to repeated `1k`/`2k` ticks. Switched to exact integer `"{x:,.0f}"` formatter; re-verified visually.
4. **Reference line crossing bar annotations (`fairness_default_rates_by_demographics.png`, `bill_amt_edge_cases.png`):** Added clean translucent white pill bounding boxes behind bar labels; re-verified visually.
5. **Legend overlapping bars (`fairness_financial_proxies.png`) & slightly clipped right title (`financial_behavior_relationships.png`):** Moved proxy legend to figure-level header and shortened right-panel title; re-verified visually.
6. **Ruff formatting & Matplotlib deprecation warning:** Wrapped long strings, removed unused `numpy`/`REPORTS_DIR` imports, split notebook root-resolution cell from `src.*` import cell (zero `E402`), and changed `vert=False` to `orientation="horizontal"`.
7. **Windows `pytest` temp directory permissions:** Documented and mitigated using `--basetemp=.tmp/pytest` on `D:` (no `C:` temp access needed).

---

## 6. Outstanding Issues & Assumptions

- **Stale Phase 0 text in earlier docs (`README.md`, several `docs/*.md`):** Left untouched intentionally to respect Phase 03 scope boundaries; can be updated during final documentation/release polish.
- **No Git repository initialized yet:** `.git/` is absent in `D:\ML-01\CodeAlpha_CreditScoringModel`.
- **Official UCI documentation gap (`PAY_* = -2, 0`):** Secondary literature interpretations are explicitly labeled non-official; bank-internal codebook confirmation is unavailable.
- **`PAY_0` chi-square cell count assumption:** One rare high-delay cell had expected count `1.99 (< 5)`; documented explicitly inside `phase_03_statistical_tests.csv` and the report.
- **Small demographic subgroups:** `EDUCATION=0` (`n=14`), `EDUCATION=6` (`n=51`), `MARRIAGE=0` (`n=54`), and `AGE 60–79` (`n=339`, ~`51` in a 15% test split) carry high sampling uncertainty.
- **Single-institution 2005 Taiwan snapshot:** Findings apply strictly to this historical dataset and educational project scope.

---

## 7. Approval Gate

Phase 03 is **complete, verified, and ready for user review**.  
No Phase 04 work (splitting, preprocessing pipelines, feature engineering implementation, or model training) has begun. Awaiting explicit user approval before proceeding to Phase 04.
