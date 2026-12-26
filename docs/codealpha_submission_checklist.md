# CodeAlpha Internship Submission Checklist

**Project:** Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Repository Target URL:** `https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel`  
**Audit Date:** 2026-12-26

> **Honesty Rule:** External publication and submission items are **never** marked complete unless actually performed and verified.

---

## Status Classification Key

- **Completed and verified** — Implemented, executed, and verified with concrete evidence in this workspace.
- **Prepared but awaiting user action** — Local deliverable drafted/ready; requires manual recording, upload, posting, or form submission by the intern.
- **Blocked by missing information / environment** — Cannot be completed inside the current environment (e.g., missing URL, credentials, or outbound DNS).
- **Not completed** — Remaining work not yet executed.

---

## Submission Requirements Checklist

| # | Requirement | Status | Evidence / Notes |
| --- | --- | --- | --- |
| 1 | GitHub repository named exactly `CodeAlpha_CreditScoringModel` | **Prepared but awaiting user action** *(or Blocked by offline DNS — check final report)* | Directory is `CodeAlpha_CreditScoringModel`. Local Git repository initialized on branch `main` with `origin` set to `https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel.git`; check Section 16 of the Phase 10 final report for live push outcome. |
| 2 | Complete source code & reproducible ML pipeline | **Completed and verified** | Modular `src/` packages (`data`, `eda`, `features`, `preprocessing`, `models`, `evaluation`, `experiments`, `explainability`, `fairness`, `app`, `utils`), `app.py`, `configs/`, `models/final/` (incl. frozen `.joblib`), `artifacts/explainability/`, `tests/` (`63` tests). |
| 3 | Project documentation (`README.md`, Model Card, guides, `LICENSE`) | **Completed and verified** | `README.md`, `LICENSE` (MIT for code; CC BY 4.0 noted for dataset), `data/README.md`, `docs/*.md`, `reports/model_card.md`, `reports/explainability/*`, `reports/fairness/*`, `reports/responsible_ai/*`, `reports/phase_10_master_audit_report.md`. |
| 4 | Dataset attribution & license compliance | **Completed and verified** | UCI ID `350`, DOI `https://doi.org/10.24432/C55S3H`, CC BY 4.0, Yeh & Lien (2009) cited across `README.md`, `data/README.md`, `LICENSE`, `reports/model_card.md`, and `app.py`. Raw CSV remains gitignored with re-download instructions. |
| 5 | Automated QA checks (`ruff`, `mypy`, `pytest`) & CI workflow | **Completed and verified** *(GitHub Actions remote run awaits push)* | Local `ruff check .` (0 issues), `mypy src app.py tests` (0 issues), `pytest` (`63 passed`). `.github/workflows/ci.yml` created and mirrored locally. Remote CI run will trigger upon push to GitHub `main`. |
| 6 | Demonstration video script & recording plan | **Prepared but awaiting user action** | `docs/demo_video_script.md` completed (2.5–3 min narration, recording sequence, title/description, privacy rules, screenshot list). |
| 7 | Demonstration video recorded, uploaded, and link added | **Not completed (awaiting user action)** | Must be screen-recorded and uploaded by the intern (YouTube / LinkedIn / Google Drive per coordinator instructions). Then replace `[DEMO_VIDEO_LINK]` in `docs/linkedin_project_announcement.md` and optionally `README.md`. |
| 8 | LinkedIn project post draft tagging `@CodeAlpha` | **Prepared but awaiting user action** | `docs/linkedin_project_announcement.md` contains both full and concise drafts with verified Phase 07/08 metrics, `@CodeAlpha` tag, GitHub URL, and demo link placeholder. |
| 9 | LinkedIn project post published (public, `@CodeAlpha` tagged) | **Not completed (awaiting user action)** | Do not auto-publish; review draft, attach recorded demo video/link, publish manually on LinkedIn, and copy the post URL. |
| 10 | Official CodeAlpha internship submission form | **Blocked by missing information** | Submission form URL is not present in the repository or provided documents. Check your official CodeAlpha onboarding email / coordinator instructions, submit the GitHub repo URL + LinkedIn post URL + any requested fields, and save confirmation. |
| 11 | Additional coordinator instructions (official WhatsApp group) | **Blocked by missing information** | External WhatsApp messages are not accessible from this environment. Review directly before submitting to catch any task-specific deadline, naming, video-length, or AI-disclosure wording requirements. |
| 12 | AI-assistance disclosure | **Completed and verified (confirm policy wording)** | Disclosed transparently in `README.md` and `docs/fairness_and_limitations.md`; verify exact wording required by CodeAlpha coordinators. |

---

## Pre-Submission Manual Actions (In Order)

1. Confirm the GitHub repository `https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel` is **public** and shows the green GitHub Actions CI badge after pushing `main`.
2. Record the 2–3 minute screen-capture video following [demo_video_script.md](demo_video_script.md) (using **only** synthetic presets).
3. Update `[DEMO_VIDEO_LINK]` in [linkedin_project_announcement.md](linkedin_project_announcement.md) and publish the LinkedIn post tagging **@CodeAlpha**.
4. Review the official CodeAlpha WhatsApp group for any updated instructions or submission deadlines.
5. Complete the designated CodeAlpha submission form and save the final submission confirmation screenshot/email.
