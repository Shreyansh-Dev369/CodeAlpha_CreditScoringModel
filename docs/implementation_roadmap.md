# Implementation Roadmap, Submission Checklist & Open Decisions

> **Status Update (Phase 10 — Final):** This document preserves the original Phase 00 planning roadmap for provenance. Phases 01–09 are complete and verified (`P06-05-rf-opt-unweighted`, v`1.0.0`, frozen threshold `t* = 0.29`, `app.py`). See [codealpha_submission_checklist.md](codealpha_submission_checklist.md) and [../reports/phase_10_master_audit_report.md](../reports/phase_10_master_audit_report.md) for final status.

*(Original Phase 0 snapshot retained below.)*

**Phase 0 Snapshot:** Architecture & Structure Only.

---

## 1. Incremental Build Roadmap (Gated)

Each phase ends with verification tests and an explicit review/approval checkpoint before proceeding.

| Phase | Scope | Planned Deliverables | Exit / Stop Gate |
| --- | --- | --- | --- |
| **Phase 0** *(Current)* | Environment audit, requirements, dataset verification, architecture, repo skeleton & docs | `README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `data/README.md`, `docs/*`, `.gitkeep` dirs | **Wait for user approval** |
| **Phase 1** | Environment setup, data loader, schema validator, stratified splitter | `.venv` on `D:`, `src/config.py`, `src/data/`, `src/utils/`, `notebooks/01_data_understanding.ipynb`, data/schema/split tests | `pytest` data tests pass; split overlap audit printed; `ruff` clean |
| **Phase 2** | Exploratory Data Analysis | `notebooks/02_exploratory_data_analysis.ipynb`, verified plots in `reports/figures/` | Real EDA insights & demographic baseline documented |
| **Phase 3** | Preprocessing & feature engineering pipelines | `src/preprocessing/`, `src/features/`, `notebooks/03_feature_engineering.ipynb`, transformer unit tests | Zero-leakage, div-by-zero & Pandas 3.x tests pass |
| **Phase 4** | Baseline & candidate model training + CV tuning | `src/models/`, `notebooks/04_model_experiments.ipynb`, CV logs, calibration evaluation, threshold selection on val | Reproducible model comparison table; final model & `t*` locked |
| **Phase 5** | Final one-shot test evaluation, explainability & fairness audit | `src/evaluation/`, final test JSON/CSV, calibration/ROC/PR/importance/fairness plots, `artifacts/` bundle | Untouched test evaluated once; full audit report |
| **Phase 6** | Streamlit educational demo app | `app/app.py`, `app/components/`, UI validator tests, manual smoke test + real screenshots | App runs cleanly; exact schema & disclaimers verified |
| **Phase 7** | Final QA, docs update, git hygiene & submission prep | Updated `README.md` with actual metrics & screenshots, full `pytest` + `ruff` + `mypy`, clean repo audit | Ready for user's GitHub push, LinkedIn post & form |

## 2. Environment Blockers & Operational Warnings

1. **CRITICAL — Drive `C:` Disk Space (`0.36 GB` free):**
   - `C:` has only `0.36 GB` free (`99.59 GB` used). Installing packages into global Python `C:\Python314` or using default `C:` pip/temp caches risks installation failure or Windows instability.
   - `D:` has `44.60 GB` free (`92.12 GB` used).
   - **Mitigation:** Before Phase 1, create `.venv` inside `D:\ML-01\CodeAlpha_CreditScoringModel\.venv` and redirect `PIP_CACHE_DIR`, `TMP`, and `TEMP` to `D:\` during package installs. Freeing space on `C:` independently is also strongly advised.
2. **Global Python Polluted & Missing Visualization/UI Packages:**
   - Global `C:\Python314` (`3.14.6`) contains an unrelated editable package (`academy-api`), and lacks `matplotlib`, `seaborn`, `streamlit`, and `jupyter`/`ipykernel`.
   - Note: `python -m pytest`, `python -m ruff`, `python -m mypy` check pending (verify scripts path when creating `.venv`).
3. **Git Default Branch & No Repo Initialized Yet:**
   - Local Git `2.55.0` defaults to `master`. `D:\ML-01\CodeAlpha_CreditScoringModel` is **not** initialized as a Git repo yet. Recommend `git init -b main` once approved.

## 3. Unresolved Decisions (Require User Approval Before Implementation)

| ID | Decision | Options | Recommendation |
| --- | --- | --- | --- |
| D-01 | Repository code license (`LICENSE` file) | MIT, Apache-2.0, or no license / all-rights-reserved *(note: UCI dataset remains CC BY 4.0)* | Confirm preferred license (MIT is typical for public internship portfolios) |
| D-02 | Python environment isolation | Project `.venv` on `D:` using Python `3.14.6` (with `PIP_CACHE_DIR` & `TMP` on `D:`) | Use `.venv` on `D:`; all required packages have verified Python 3.14 wheels |
| D-03 | Git initialization & default branch | `git init -b main` inside `CodeAlpha_CreditScoringModel/` | Initialize with `main` branch during Phase 1 |
| D-04 | Exact duplicate `(23 features + Y)` handling | Keep all `30,000` rows (since 97/108 dup profiles are legitimate inactive accounts) + run sensitivity check vs. drop exact dupes | Keep all rows in primary split; report deduplicated CV sensitivity check |
| D-05 | Cost-ratio framing for threshold `t*` | F1-optimal on validation vs. illustrative cost ratio (e.g., `FN:FP = 3:1` or `5:1`) | Show `t = 0.50`, F1-optimal `t*`, and sensitivity table across illustrative cost ratios |
| D-06 | Raw CSV storage in repo | Gitignored + download script (current `.gitignore`) vs. committing the 2.9 MB CSV | Keep gitignored with documented SHA-256 + automated download/verify script |
| D-07 | Jupyter execution tooling | Install `ipykernel` inside `.venv` (for VS Code notebooks) vs. skip notebooks? | Install `ipykernel` if running `.ipynb` locally; keeps EDA transparent |
| D-08 | AI-assistance disclosure wording | Follow CodeAlpha's current official internship guidance | Confirm exact disclosure policy in coordinator instructions |

## 4. Future Internship Submission Checklist (Manual — Do Not Auto-Submit)

- [ ] Repository created on GitHub named exactly **`CodeAlpha_CreditScoringModel`**.
- [ ] All code, notebooks, docs, `requirements.txt`, `pyproject.toml`, and `LICENSE` pushed cleanly (no `.venv`, `.env`, caches, or unverified artifacts).
- [ ] `README.md` updated with **actual** experimental results, dataset citation (DOI + CC BY 4.0), and real screenshots of the Streamlit app/plots.
- [ ] `pytest`, `ruff check .`, and `mypy` pass cleanly with outputs verified.
- [ ] Fresh-clone reproducibility tested (download raw data → verify SHA-256 → train → evaluate → launch app).
- [ ] Short screen-recorded **LinkedIn demonstration video** explaining problem, pipeline, results, fairness/limitations, and app demo (tag `@CodeAlpha`, include GitHub URL).
- [ ] Official **CodeAlpha Task Submission Form** completed with GitHub repo URL, LinkedIn post URL, and any coordinator-requested fields.
- [ ] Applicable AI-assistance disclosure included honestly.