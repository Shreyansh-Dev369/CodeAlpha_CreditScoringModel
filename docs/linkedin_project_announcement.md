# LinkedIn Project Announcement Drafts

**Status:** Prepared for author review — **not published yet**. Replace `[DEMO_VIDEO_LINK]` once the screen-recorded demonstration video is uploaded.

---

## Version 1 — Full Professional Post

I've completed **Credit Scoring Model (`CodeAlpha_CreditScoringModel`)** as part of my **CodeAlpha Machine Learning Internship (ML-01)** — an end-to-end, educational credit-default risk estimator built on the **UCI Default of Credit Card Clients** dataset (ID: 350, DOI: `10.24432/C55S3H`, CC BY 4.0, Yeh & Lien, 2009).

Rather than jumping straight from a CSV to a single accuracy score, I structured the project across 10 engineering phases focused on leakage prevention, reproducibility, explainability, and honest evaluation:

**What's inside:**
- **Data audit & leakage-safe pipeline:** SHA-256 verified raw data (`30,000` records, `22.12%` default rate), stratified `70 / 15 / 15` split, `19` raw financial inputs + `24` stateless engineered features (utilization ratios, delinquency counts, lag-aligned pay-to-bill ratios, and monthly trends), and strict exclusion of `ID` plus demographic attributes (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`).
- **Model comparison & optimization:** Benchmarked Dummy baselines, Logistic Regression, Decision Tree, and Random Forest using 5-fold train-only stratified cross-validation. Selected an unweighted tuned Random Forest (`300` trees, `max_depth=6`, `min_samples_leaf=20`, `max_features=0.4`, `entropy`) after comparing raw, Platt (sigmoid), and isotonic calibration on validation.
- **Thresholding & locked test evaluation:** Froze threshold `t* = 0.29` (validation F1-optimal) before running a single lock-guarded evaluation on the untouched test set (`n = 4,500`):
  - **ROC-AUC:** `0.7813` (95% CI `[0.7648, 0.7976]`)
  - **PR-AUC:** `0.5576` (95% CI `[0.5282, 0.5873]`)
  - **F1-Score (Class 1):** `0.5363` | **Recall:** `0.5532` | **Precision:** `0.5203`
  - **Brier Score:** `0.1348` | **ECE (10 quantile bins):** `0.0100`
  - *Note: `44.7%` of test defaults are still missed at `t* = 0.29` — headline accuracy (`78.82%` vs. `81.80%` at `t=0.50`) doesn't tell the full story.*
- **Explainability & fairness audit:** Permutation and grouped permutation importance plus exact Saabas tree-path decomposition (since `shap` was not installed in this environment). A read-only audit on the excluded demographic columns showed that "fairness through unawareness" fails empirically: proxy-mediated gaps persist across `EDUCATION` (`DPR = 0.72` on test, `6.2 pp` FPR gap) and `AGE_BAND` (`10.2 pp` recall gap).
- **Interactive Streamlit app & QA:** 5-page local demo (`Overview`, `Credit Default Prediction`, `Model Information`, `Explainability`, `Responsible AI`) with strict zero-clipping input validation, no database/input storage, a 20-section Model Card, Ruff/Mypy checks, GitHub Actions CI, and 63 automated Pytest tests.

**Important scope note:** Because the dataset reflects a single Taiwanese bank in 2005 (NT$), this is strictly an **educational portfolio project** — not a real-world credit approval, bureau scoring, or legally compliant lending system.

GitHub: https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel
Demo Video: `[DEMO_VIDEO_LINK]`

Thank you to **@CodeAlpha** for the structured internship project brief!

#CodeAlpha #MachineLearning #DataScience #CreditScoring #ResponsibleAI #ExplainableAI #ScikitLearn #Streamlit #Python

---

## Version 2 — Concise Alternative

Completed **CodeAlpha_CreditScoringModel** for my **@CodeAlpha** Machine Learning Internship!

Built an educational, leakage-safe credit-default risk pipeline and interactive **Streamlit** app on the **UCI Default of Credit Card Clients** dataset (`30,000` records, 2005 Taiwan, CC BY 4.0):
- `19` raw financial inputs + `24` stateless engineered features (excluding `ID` & demographics)
- Stratified `70/15/15` split, 5-fold CV tuning across Dummy, Logistic Regression, Decision Tree & Random Forest, calibration check & frozen threshold (`t* = 0.29`)
- Locked untouched test results (`n = 4,500`): **ROC-AUC `0.7813`**, **PR-AUC `0.5576`**, **F1 `0.5363`**, **Recall `0.5532`**, **Precision `0.5203`**, **Brier `0.1348`**
- Exact Saabas & permutation explainability + fairness audit (surfacing persistent proxy gaps across `EDUCATION` & `AGE_BAND` despite excluding demographics)
- Model Card, Ruff/Mypy checks, GitHub Actions CI, and 63 Pytest tests

*Strictly educational — built on historical 2005 data, not for real-world lending decisions.*

GitHub: https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel
Demo: `[DEMO_VIDEO_LINK]`

#CodeAlpha #MachineLearning #CreditScoring #ResponsibleAI #Streamlit #Python
