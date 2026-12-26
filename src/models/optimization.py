"""Phase 06 hyperparameter optimization, feature-set ablation & probability diagnostics.

Strictly uses X_train/y_train for CV tuning and X_validation/y_validation for comparison.
Never loads X_test.csv or y_test.csv. Never modifies Phase 05 baseline artifacts.

Run with:
    python -m src.models.optimization
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    METRICS_DIR,
    PRIMARY_FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.optimization_plots import generate_phase06_figures
from src.features.feature_definitions import (
    CLIPPED_RATIO_COLUMNS,
    PAY_CATEGORICAL_COLUMNS,
    SKEWED_MONETARY_COLUMNS,
    STANDARD_NUMERIC_COLUMNS,
)
from src.models.baseline_models import load_train_and_validation_splits
from src.models.model_factory import extract_model_complexity
from src.preprocessing.pipelines import (
    TreePayEncoding,
    build_logreg_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
)
from src.preprocessing.transformers import SignedLog1pTransformer, TrainQuantileClipper
from src.utils.model_persistence import load_model_bundle, save_model_bundle

OPT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "model_optimization.json"
MODEL_COMPARISON_DIR: Path = REPORTS_DIR / "model_comparison"


def load_optimization_config(config_path: Path = OPT_CONFIG_PATH) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    return data


def _build_core33_preprocessor(family: str) -> Pipeline:
    """Build preprocessor for the 33-col domain-reduced subset (no redundant raw lags)."""
    dropped = {
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    }
    pay_cols = list(PAY_CATEGORICAL_COLUMNS)
    skewed_cols = [c for c in SKEWED_MONETARY_COLUMNS if c not in dropped]
    clipped_cols = list(CLIPPED_RATIO_COLUMNS)
    std_cols = list(STANDARD_NUMERIC_COLUMNS)

    if family == "logistic_regression":
        ct = ColumnTransformer(
            transformers=[
                (
                    "pay_status_ohe",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    pay_cols,
                ),
                (
                    "skewed_monetary",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("signed_log1p", SignedLog1pTransformer()),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    skewed_cols,
                ),
                (
                    "clipped_ratios",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "train_clipper",
                                TrainQuantileClipper(lower_quantile=0.0, upper_quantile=0.99),
                            ),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    clipped_cols,
                ),
                (
                    "standard_numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    std_cols,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    ct_tree = ColumnTransformer(
        transformers=[
            (
                "pay_status",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                pay_cols,
            ),
            (
                "numeric_unscaled",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                [*skewed_cols, *clipped_cols, *std_cols],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("preprocessor", ct_tree)])


def build_optimization_pipeline(
    family: str,
    *,
    feature_set: str = "engineered_43",
    tree_pay_encoding: TreePayEncoding = "ordinal_int",
) -> Pipeline:
    """Construct an unfitted Pipeline(preprocessor, classifier) for tuning/ablation."""
    if feature_set == "core_33":
        preproc = _build_core33_preprocessor(family)
    elif feature_set == "raw_19":
        if family == "logistic_regression":
            preproc = build_logreg_preprocessing_pipeline(
                include_engineered=False, from_raw_19=False
            )
        else:
            preproc = build_tree_preprocessing_pipeline(
                include_engineered=False, pay_encoding=tree_pay_encoding, from_raw_19=False
            )
    else:
        if family == "logistic_regression":
            preproc = build_logreg_preprocessing_pipeline(
                include_engineered=True, from_raw_19=False
            )
        else:
            preproc = build_tree_preprocessing_pipeline(
                include_engineered=True, pay_encoding=tree_pay_encoding, from_raw_19=False
            )

    if family == "logistic_regression":
        clf: Any = LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000, random_state=42)
    elif family == "decision_tree":
        clf = DecisionTreeClassifier(random_state=42)
    elif family == "random_forest":
        clf = RandomForestClassifier(random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Unsupported model family: '{family}'.")

    return Pipeline([("preprocessor", preproc.named_steps["preprocessor"]), ("classifier", clf)])


def _slice_feature_set(df: pd.DataFrame, feature_set: str, cfg: dict[str, Any]) -> pd.DataFrame:
    if feature_set == "raw_19":
        return df.loc[:, list(PRIMARY_FEATURE_COLUMNS)].copy()
    if feature_set == "core_33":
        drops = set(cfg["feature_sets"]["core_33"]["drop_raw_lags"])
        keep = [c for c in df.columns if c not in drops]
        return df.loc[:, keep].copy()
    return df.copy()


def _probability_summary(probs: np.ndarray[Any, Any]) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(probs)), 4),
        "std": round(float(np.std(probs)), 4),
        "min": round(float(np.min(probs)), 4),
        "p05": round(float(np.quantile(probs, 0.05)), 4),
        "median": round(float(np.median(probs)), 4),
        "p95": round(float(np.quantile(probs, 0.95)), 4),
        "max": round(float(np.max(probs)), 4),
    }


def _strip_prefix(params: dict[str, Any]) -> dict[str, Any]:
    return {k.replace("classifier__", ""): v for k, v in params.items()}


def run_feature_set_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    cfg: dict[str, Any],
    cv: StratifiedKFold,
    threshold: float,
) -> pd.DataFrame:
    """Controlled CV & validation ablation: raw_19 vs engineered_43 vs core_33 (+ tree OHE)."""
    ablation_specs: list[tuple[str, str, str, TreePayEncoding]] = [
        ("AB-LR-raw19", "logistic_regression", "raw_19", "ordinal_int"),
        ("AB-LR-eng43", "logistic_regression", "engineered_43", "ordinal_int"),
        ("AB-LR-core33", "logistic_regression", "core_33", "ordinal_int"),
        ("AB-RF-raw19-ord", "random_forest", "raw_19", "ordinal_int"),
        ("AB-RF-eng43-ord", "random_forest", "engineered_43", "ordinal_int"),
        ("AB-RF-core33-ord", "random_forest", "core_33", "ordinal_int"),
        ("AB-RF-eng43-ohe", "random_forest", "engineered_43", "onehot"),
    ]
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "balanced_accuracy": "balanced_accuracy",
    }
    rows: list[dict[str, Any]] = []
    for ab_id, family, fset, pay_enc in ablation_specs:
        X_tr_s = _slice_feature_set(X_train, fset, cfg)
        X_va_s = _slice_feature_set(X_val, fset, cfg)
        pipe = build_optimization_pipeline(family, feature_set=fset, tree_pay_encoding=pay_enc)
        if family == "logistic_regression":
            pipe.set_params(
                classifier__alpha=1.0, classifier__l1_ratio=0.0, classifier__solver="lbfgs"
            )
        else:
            pipe.set_params(
                classifier__n_estimators=200,
                classifier__max_depth=10,
                classifier__min_samples_leaf=10,
                classifier__max_features="sqrt",
                classifier__random_state=42,
                classifier__n_jobs=-1,
            )

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_res = cross_validate(pipe, X_tr_s, y_train, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_tr_s, y_train)
        dur = time.perf_counter() - t0

        val_prob = pipe.predict_proba(X_va_s)[:, 1]
        vm = compute_classification_metrics(y_val, val_prob, threshold=threshold)
        rows.append(
            {
                "ablation_id": ab_id,
                "family": family,
                "feature_set": fset,
                "tree_pay_encoding": pay_enc if family != "logistic_regression" else "onehot",
                "input_feature_count": int(X_tr_s.shape[1]),
                "cv_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 6),
                "cv_pr_auc_std": round(float(np.std(cv_res["test_pr_auc"], ddof=1)), 6),
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 6),
                "cv_roc_auc_std": round(float(np.std(cv_res["test_roc_auc"], ddof=1)), 6),
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 6),
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1": vm["f1"],
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "val_balanced_accuracy": vm["balanced_accuracy"],
                "val_brier_score": vm["brier_score"],
                "duration_s": round(dur, 2),
            }
        )
    return pd.DataFrame(rows)


def run_phase06_optimization(
    config: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
    baseline_models_dir: Path | None = None,
    models_dir: Path | None = None,
    figures_dir: Path | None = None,
    experiments_csv: Path | None = None,
    comparison_dir: Path | None = None,
    metrics_dir: Path | None = None,
    run_ablation: bool = True,
) -> dict[str, Any]:
    """Run controlled Phase 06 tuning, feature ablation, prob quality, and artifact saves."""
    cfg = config or load_optimization_config()
    d_dir = data_dir or (PROJECT_ROOT / cfg["data_dir"])
    b_dir = baseline_models_dir or (PROJECT_ROOT / cfg["baseline_models_dir"])
    m_dir = models_dir or (PROJECT_ROOT / cfg["models_dir"])
    f_dir = figures_dir or (PROJECT_ROOT / cfg["figures_dir"])
    e_csv = experiments_csv or (PROJECT_ROOT / cfg["experiments_csv"])
    c_dir = comparison_dir or MODEL_COMPARISON_DIR
    met_dir = metrics_dir or METRICS_DIR

    m_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_train_and_validation_splits(
        d_dir, target_column=str(cfg["target_column"])
    )
    threshold = float(cfg["decision_threshold"])
    seed = int(cfg["random_state"])
    cv_cfg = cfg["cv"]
    cv = StratifiedKFold(
        n_splits=int(cv_cfg["n_splits"]),
        shuffle=bool(cv_cfg["shuffle"]),
        random_state=int(cv_cfg["random_state"]),
    )
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "balanced_accuracy": "balanced_accuracy",
    }
    refit_metric = str(cfg["refit_metric"])

    experiment_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    opt_summary_rows: list[dict[str, Any]] = []
    cv_fold_records: list[dict[str, Any]] = []
    prob_map: dict[str, np.ndarray[Any, Any]] = {}
    brier_map: dict[str, float] = {}
    prob_quality_rows: list[dict[str, Any]] = []
    detailed_results: list[dict[str, Any]] = []

    for spec in cfg["experiments"]:
        exp_id = str(spec["experiment_id"])
        base_id = str(spec["baseline_ref_id"])
        family = str(spec["family"])
        fset = str(spec["feature_set"])
        search_method = str(spec["search_method"])

        X_tr_s = _slice_feature_set(X_train, fset, cfg)
        X_va_s = _slice_feature_set(X_val, fset, cfg)
        base_pipe = build_optimization_pipeline(family, feature_set=fset)

        if search_method == "GridSearchCV":
            search_space = spec["param_grid"]
            search: Any = GridSearchCV(
                estimator=base_pipe,
                param_grid=search_space,
                scoring=scoring,
                refit=refit_metric,
                cv=cv,
                n_jobs=1,
                return_train_score=False,
            )
        else:
            search_space = spec["param_distributions"]
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=search_space,
                n_iter=int(spec["n_iter"]),
                scoring=scoring,
                refit=refit_metric,
                cv=cv,
                random_state=seed,
                n_jobs=1,
                return_train_score=False,
            )

        captured_warnings: list[str] = []
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X_tr_s, y_train)
            duration = time.perf_counter() - t0
            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                if msg not in captured_warnings:
                    captured_warnings.append(msg)

        best_pipe: Pipeline = search.best_estimator_
        best_idx = int(search.best_index_)
        best_params = _strip_prefix(search.best_params_)
        n_candidates = int(len(search.cv_results_["params"]))

        # Extract fold-level CV results for the winning candidate
        cv_summary: dict[str, float] = {}
        for m_key in scoring:
            mean_v = float(search.cv_results_[f"mean_test_{m_key}"][best_idx])
            std_v = float(search.cv_results_[f"std_test_{m_key}"][best_idx])
            cv_summary[f"cv_{m_key}_mean"] = round(mean_v, 6)
            cv_summary[f"cv_{m_key}_std"] = round(std_v, 6)

        for fold_i in range(int(cv_cfg["n_splits"])):
            cv_fold_records.append(
                {
                    "experiment_id": exp_id,
                    "model_name": spec["model_name"],
                    "fold": fold_i + 1,
                    "pr_auc": float(search.cv_results_[f"split{fold_i}_test_pr_auc"][best_idx]),
                    "roc_auc": float(search.cv_results_[f"split{fold_i}_test_roc_auc"][best_idx]),
                    "f1": float(search.cv_results_[f"split{fold_i}_test_f1"][best_idx]),
                    "recall": float(search.cv_results_[f"split{fold_i}_test_recall"][best_idx]),
                }
            )

        train_prob = best_pipe.predict_proba(X_tr_s)[:, 1]
        val_prob = best_pipe.predict_proba(X_va_s)[:, 1]
        tm = compute_classification_metrics(y_train, train_prob, threshold=threshold)
        vm = compute_classification_metrics(y_val, val_prob, threshold=threshold)
        complexity = extract_model_complexity(best_pipe, family)

        # Save optimized complete pipeline bundle
        metadata = {
            "model_name": spec["model_name"],
            "family": family,
            "baseline_ref_id": base_id,
            "status": "optimized",
            "search_method": search_method,
            "n_candidates": n_candidates,
            "refit_metric": refit_metric,
            "best_params": best_params,
            "feature_set": fset,
            "preprocessing_config": spec["preprocessing_config"],
            "class_weight_mode": spec["class_weight_mode"],
            "feature_names_input": list(X_tr_s.columns),
            "input_feature_count": int(X_tr_s.shape[1]),
            "random_state": seed,
            "decision_threshold": threshold,
            "dataset_version": str(cfg["dataset_version"]),
            "training_duration_s": round(duration, 4),
            "test_set_touched": False,
            "complexity": complexity,
            "cv_summary": cv_summary,
            "train_metrics": tm,
            "validation_metrics": vm,
            "warnings": captured_warnings,
            "saved_at_utc": datetime.now(tz=UTC).isoformat(),
            "package_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
        }
        model_path, meta_path = save_model_bundle(
            best_pipe, artifact_dir=m_dir, experiment_id=exp_id, metadata=metadata
        )

        # Load paired Phase 05 baseline read-only for comparison (if present)
        base_joblib = b_dir / f"{base_id}.joblib"
        base_tm: dict[str, Any] = {}
        base_vm: dict[str, Any] = {}
        if base_joblib.is_file():
            _, b_meta = load_model_bundle(base_joblib)
            base_tm = b_meta["train_metrics"]
            base_vm = b_meta["validation_metrics"]
            pair_label = (
                spec["model_name"]
                .replace("LogisticRegression", "LogReg")
                .replace("DecisionTree", "DTree")
                .replace("RandomForest", "RF")
                .replace(" (opt, ", " (")
            )
            paired_rows.append(
                {
                    "pair_label": pair_label,
                    "baseline_id": base_id,
                    "optimized_id": exp_id,
                    "baseline_precision": base_vm["precision"],
                    "optimized_precision": vm["precision"],
                    "baseline_recall": base_vm["recall"],
                    "optimized_recall": vm["recall"],
                    "baseline_f1": base_vm["f1"],
                    "optimized_f1": vm["f1"],
                    "baseline_roc_auc": base_vm["roc_auc"],
                    "optimized_roc_auc": vm["roc_auc"],
                    "baseline_pr_auc": base_vm["pr_auc"],
                    "optimized_pr_auc": vm["pr_auc"],
                    "baseline_balanced_accuracy": base_vm["balanced_accuracy"],
                    "optimized_balanced_accuracy": vm["balanced_accuracy"],
                    "baseline_brier": base_vm["brier_score"],
                    "optimized_brier": vm["brier_score"],
                    "baseline_gap_roc_auc": round(
                        float(base_tm["roc_auc"] - base_vm["roc_auc"]), 6
                    ),
                    "optimized_gap_roc_auc": round(float(tm["roc_auc"] - vm["roc_auc"]), 6),
                    "baseline_gap_pr_auc": round(float(base_tm["pr_auc"] - base_vm["pr_auc"]), 6),
                    "optimized_gap_pr_auc": round(float(tm["pr_auc"] - vm["pr_auc"]), 6),
                }
            )

        short_name = (
            spec["model_name"]
            .replace("LogisticRegression", "LogReg")
            .replace("DecisionTree", "DTree")
            .replace("RandomForest", "RF")
            .replace(" (opt, ", " (")
        )
        prob_map[short_name] = val_prob
        brier_map[short_name] = float(vm["brier_score"])
        prob_quality_rows.append(
            {
                "experiment_id": exp_id,
                "model_name": spec["model_name"],
                "class_weight_mode": spec["class_weight_mode"],
                "val_base_rate": round(float(y_val.mean()), 4),
                "brier_score": vm["brier_score"],
                **_probability_summary(val_prob),
            }
        )

        opt_summary_rows.append(
            {
                "experiment_id": exp_id,
                "short_name": short_name,
                "model_name": spec["model_name"],
                "train_roc_auc": tm["roc_auc"],
                "val_roc_auc": vm["roc_auc"],
                "train_pr_auc": tm["pr_auc"],
                "val_pr_auc": vm["pr_auc"],
                "train_f1": tm["f1"],
                "val_f1": vm["f1"],
                "train_recall": tm["recall"],
                "val_recall": vm["recall"],
                "val_precision": vm["precision"],
                "val_balanced_accuracy": vm["balanced_accuracy"],
                "val_brier_score": vm["brier_score"],
            }
        )

        experiment_rows.append(
            {
                "experiment_id": exp_id,
                "model_name": spec["model_name"],
                "status": "optimized",
                "search_method": search_method,
                "n_candidates": n_candidates,
                "search_space_json": json.dumps(search_space, sort_keys=True),
                "best_params_json": json.dumps(best_params, sort_keys=True),
                "feature_set_version": fset,
                "class_imbalance_strategy": spec["class_weight_mode"],
                "random_state": seed,
                "training_duration_s": round(duration, 4),
                **cv_summary,
                "train_accuracy": tm["accuracy"],
                "train_f1": tm["f1"],
                "train_roc_auc": tm["roc_auc"],
                "train_pr_auc": tm["pr_auc"],
                "val_accuracy": vm["accuracy"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1": vm["f1"],
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "val_specificity": vm["specificity"],
                "val_balanced_accuracy": vm["balanced_accuracy"],
                "val_mcc": vm["mcc"],
                "val_brier_score": vm["brier_score"],
                "artifact_size_bytes": int(model_path.stat().st_size),
                "complexity_json": json.dumps(complexity, sort_keys=True),
                "warnings": " | ".join(captured_warnings),
                "date_utc": datetime.now(tz=UTC).isoformat(),
            }
        )
        detailed_results.append(
            {
                "experiment_id": exp_id,
                "baseline_ref_id": base_id,
                "model_name": spec["model_name"],
                "class_weight_mode": spec["class_weight_mode"],
                "search_method": search_method,
                "n_candidates": n_candidates,
                "best_params": best_params,
                "training_duration_s": round(duration, 4),
                "complexity": complexity,
                "cv_summary": cv_summary,
                "train_metrics": tm,
                "validation_metrics": vm,
                "baseline_validation_metrics": base_vm,
                "warnings": captured_warnings,
                "model_path": str(model_path),
                "metadata_path": str(meta_path),
                "artifact_size_bytes": int(model_path.stat().st_size),
            }
        )

    exp_df = pd.DataFrame(experiment_rows)
    exp_df.to_csv(e_csv, index=False)

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(c_dir / "phase_06_baseline_vs_optimized.csv", index=False)
    pd.DataFrame(prob_quality_rows).to_csv(
        met_dir / "phase_06_probability_quality.csv", index=False
    )
    pd.DataFrame(cv_fold_records).to_csv(met_dir / "phase_06_cv_fold_results.csv", index=False)

    ablation_records: list[dict[str, Any]] = []
    if run_ablation:
        ab_df = run_feature_set_ablation(
            X_train, y_train, X_val, y_val, cfg=cfg, cv=cv, threshold=threshold
        )
        ab_df.to_csv(met_dir / "phase_06_feature_ablation.csv", index=False)
        ablation_records = ab_df.to_dict(orient="records")

    saved_figs: list[Path] = []
    if not paired_df.empty:
        saved_figs = generate_phase06_figures(
            paired_df=paired_df,
            opt_summary_df=pd.DataFrame(opt_summary_rows),
            cv_fold_records=cv_fold_records,
            y_val=y_val.to_numpy(),
            prob_map=prob_map,
            brier_map=brier_map,
            figures_dir=f_dir,
        )

    summary = {
        "phase": "06",
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "test_set_loaded_or_evaluated": False,
        "threshold_optimized": False,
        "fixed_threshold": threshold,
        "refit_metric": refit_metric,
        "experiments_count": len(detailed_results),
        "smote_run": False,
        "smote_note": (
            "imbalanced-learn not installed; class_weight='balanced' evaluated directly. "
            "Deferred because ranking metrics (ROC-AUC/PR-AUC) stayed similar with class weighting."
        ),
        "feature_ablation": ablation_records,
        "probability_quality": prob_quality_rows,
        "saved_figures": [str(p) for p in saved_figs],
        "results": detailed_results,
    }
    (met_dir / "phase_06_optimization_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase06_optimization(run_ablation=True)
    print(
        f"Phase 06 complete | opt_models={out['experiments_count']} | "
        f"figures={len(out['saved_figures'])} | test_touched={out['test_set_loaded_or_evaluated']}"
    )
    for r in out["results"]:
        vm = r["validation_metrics"]
        cvs = r["cv_summary"]
        print(
            f"  {r['experiment_id']:30s} | "
            f"CV PR={cvs['cv_pr_auc_mean']:.4f}±{cvs['cv_pr_auc_std']:.4f} "
            f"| Val P={vm['precision']:.4f} R={vm['recall']:.4f} F1={vm['f1']:.4f} "
            f"AUC={vm['roc_auc']:.4f} PR={vm['pr_auc']:.4f} Brier={vm['brier_score']:.4f} "
            f"({r['training_duration_s']:.1f}s)"
        )
