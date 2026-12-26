"""Model factory building unfitted preprocessing-plus-classifier sklearn Pipelines."""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.pipelines import (
    build_logreg_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
)


def build_estimator(family: str, params: dict[str, Any]) -> Any:
    """Instantiate an unfitted classifier matching ``family`` and ``params``."""
    if family == "dummy":
        return DummyClassifier(**params)
    if family == "logistic_regression":
        return LogisticRegression(**params)
    if family == "decision_tree":
        return DecisionTreeClassifier(**params)
    if family == "random_forest":
        return RandomForestClassifier(**params)
    raise ValueError(f"Unsupported model family: '{family}'.")


def build_preprocessor(preprocessing_config: str) -> Pipeline:
    """Build the unfitted Phase 04 preprocessing pipeline (expects exported 43-col X)."""
    if preprocessing_config == "config_a_logreg":
        return build_logreg_preprocessing_pipeline(
            include_engineered=True,
            upper_clip_quantile=0.99,
            from_raw_19=False,
        )
    if preprocessing_config == "config_b_tree_ordinal":
        return build_tree_preprocessing_pipeline(
            include_engineered=True,
            pay_encoding="ordinal_int",
            from_raw_19=False,
        )
    raise ValueError(f"Unsupported preprocessing config: '{preprocessing_config}'.")


def build_model_pipeline(spec: dict[str, Any]) -> Pipeline:
    """Build a complete unfitted ``Pipeline([preprocessor, classifier])`` from spec."""
    preproc = build_preprocessor(str(spec["preprocessing_config"]))
    clf = build_estimator(str(spec["family"]), dict(spec["params"]))
    return Pipeline(
        steps=[
            ("preprocessor", preproc.named_steps["preprocessor"]),
            ("classifier", clf),
        ]
    )


def extract_model_complexity(pipeline: Pipeline, family: str) -> dict[str, Any]:
    """Extract interpretable complexity / convergence diagnostics from a fitted pipeline."""
    clf = pipeline.named_steps["classifier"]
    if family == "dummy":
        return {"strategy": str(clf.strategy)}
    if family == "logistic_regression":
        return {
            "n_features_transformed": int(clf.coef_.shape[1]),
            "n_iter": [int(i) for i in clf.n_iter_.tolist()],
            "max_iter": int(clf.max_iter),
            "coef_l2_norm": round(float((clf.coef_**2).sum() ** 0.5), 4),
            "intercept": round(float(clf.intercept_[0]), 6),
        }
    if family == "decision_tree":
        return {
            "tree_depth": int(clf.get_depth()),
            "n_leaves": int(clf.get_n_leaves()),
            "n_nodes": int(clf.tree_.node_count),
        }
    if family == "random_forest":
        depths = [int(est.get_depth()) for est in clf.estimators_]
        leaves = [int(est.get_n_leaves()) for est in clf.estimators_]
        nodes = [int(est.tree_.node_count) for est in clf.estimators_]
        return {
            "n_estimators": int(len(clf.estimators_)),
            "avg_tree_depth": round(sum(depths) / len(depths), 2),
            "max_tree_depth_observed": max(depths),
            "avg_leaves": round(sum(leaves) / len(leaves), 2),
            "total_nodes": sum(nodes),
        }
    return {}
