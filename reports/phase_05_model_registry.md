# Phase 05 — Baseline Model Registry

All artifacts live in `models/baseline/` (Joblib `.joblib` files are gitignored via `*.joblib`; paired JSON metadata manifests capture exact provenance, schema, hyperparams, complexity, warnings, and metrics). Every saved bundle is a **complete `Pipeline([("preprocessor", ...), ("classifier", ...)])`** — zero bare estimators persisted.

| Experiment ID | Model Name | Artifact File | Bytes | Metadata File | Preprocessing | Threshold | Val ROC-AUC | Val PR-AUC | Val Brier | Test Touched? |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `P05-01-dummy-most-frequent` | DummyClassifier (most_frequent) | `P05-01-dummy-most-frequent.joblib` | `1,782` | `P05-01-dummy-most-frequent.metadata.json` | Config B | 0.50 | 0.5000 | 0.2211 | 0.2211 | **No** |
| `P05-02-dummy-prior` | DummyClassifier (prior) | `P05-02-dummy-prior.joblib` | `1,777` | `P05-02-dummy-prior.metadata.json` | Config B | 0.50 | 0.5000 | 0.2211 | 0.1722 | **No** |
| `P05-03-logreg-baseline` | LogisticRegression (unweighted) | `P05-03-logreg-baseline.joblib` | `4,566` | `P05-03-logreg-baseline.metadata.json` | Config A | 0.50 | 0.7698 | 0.5277 | 0.1379 | **No** |
| `P05-04-logreg-balanced` | LogisticRegression (balanced) | `P05-04-logreg-balanced.joblib` | `4,568` | `P05-04-logreg-balanced.metadata.json` | Config A | 0.50 | 0.7715 | 0.5227 | 0.1839 | **No** |
| `P05-05-dtree-baseline` | DecisionTree (unweighted, d=8) | `P05-05-dtree-baseline.joblib` | `10,827` | `P05-05-dtree-baseline.metadata.json` | Config B | 0.50 | 0.7431 | 0.4961 | 0.1445 | **No** |
| `P05-06-dtree-balanced` | DecisionTree (balanced, d=8) | `P05-06-dtree-balanced.joblib` | `13,619` | `P05-06-dtree-balanced.metadata.json` | Config B | 0.50 | 0.7402 | 0.5010 | 0.1928 | **No** |
| `P05-07-rf-baseline` | RandomForest (unweighted, 200t) | `P05-07-rf-baseline.joblib` | `5,355,878` | `P05-07-rf-baseline.metadata.json` | Config B | 0.50 | 0.7758 | 0.5486 | 0.1367 | **No** |
| `P05-08-rf-balanced` | RandomForest (balanced, 200t) | `P05-08-rf-balanced.joblib` | `6,015,775` | `P05-08-rf-balanced.metadata.json` | Config B | 0.50 | 0.7761 | 0.5499 | 0.1698 | **No** |

*Input contract:* All `8` bundles expect the `43` ordered Phase 04 columns (`X_{split}.csv`, `dataset_version = uci_350_phase_04_v1`). Load cleanly via `src.utils.model_persistence.load_model_bundle(path)`.
