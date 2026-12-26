"""Fairness audit metric computation for frozen Phase 07 predictions.

Preserves original UCI encodings without silently merging categories. Collapsed sensitivity
views are computed alongside raw views and clearly labeled.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.config import FAIRNESS_AUDIT_COLUMNS
from src.evaluation.metrics import compute_classification_metrics, validate_probabilities

WILSON_Z_95: float = 1.959963984540054

SEX_LABELS: dict[int, str] = {1: "1: Male", 2: "2: Female"}
EDUCATION_LABELS: dict[int, str] = {
    0: "0: Undocumented (0)",
    1: "1: Graduate",
    2: "2: University",
    3: "3: High School",
    4: "4: Others",
    5: "5: Undocumented (5)",
    6: "6: Undocumented (6)",
}
EDUCATION_COLLAPSED_MAP: dict[int, str] = {
    0: "0,4,5,6: Others/Undoc.",
    1: "1: Graduate",
    2: "2: University",
    3: "3: High School",
    4: "0,4,5,6: Others/Undoc.",
    5: "0,4,5,6: Others/Undoc.",
    6: "0,4,5,6: Others/Undoc.",
}
MARRIAGE_LABELS: dict[int, str] = {
    0: "0: Undocumented (0)",
    1: "1: Married",
    2: "2: Single",
    3: "3: Others",
}
MARRIAGE_COLLAPSED_MAP: dict[int, str] = {
    0: "0,3: Others/Undoc.",
    1: "1: Married",
    2: "2: Single",
    3: "0,3: Others/Undoc.",
}
AGE_BAND_ORDER: tuple[str, ...] = ("21-29", "30-39", "40-49", "50-59", "60-79")


def wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float | None, float | None]:
    """Compute exact Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)


def assign_age_bands(age_series: pd.Series) -> pd.Series:
    """Map integer AGE values into explicit non-overlapping audit bands matching Phase 03."""
    bins = [20, 29, 39, 49, 59, 79]
    banded = pd.cut(
        age_series.astype(float),
        bins=bins,
        labels=list(AGE_BAND_ORDER),
        right=True,
        include_lowest=True,
    )
    out = banded.astype(object).where(banded.notna(), "Missing/Out-of-range")
    return pd.Series(out, index=age_series.index, name="AGE_BAND")


def _build_grouping_specs(
    demographics_df: pd.DataFrame,
) -> list[tuple[str, str, pd.Series, list[str]]]:
    """Build raw and explicitly labeled collapsed demographic audit groupings."""
    for col in FAIRNESS_AUDIT_COLUMNS:
        if col not in demographics_df.columns:
            raise ValueError(f"Missing required demographic audit column: {col}")

    def _map_codes(series: pd.Series, mapping: dict[int, str]) -> pd.Series:
        out: list[str] = []
        for val in series:
            if pd.isna(val):
                out.append("Missing")
            else:
                ival = int(val)
                out.append(mapping.get(ival, f"{ival}: Unexpected ({ival})"))
        return pd.Series(out, index=series.index)

    sex_s = _map_codes(demographics_df["SEX"], SEX_LABELS)
    edu_s = _map_codes(demographics_df["EDUCATION"], EDUCATION_LABELS)
    edu_c = _map_codes(demographics_df["EDUCATION"], EDUCATION_COLLAPSED_MAP)
    mar_s = _map_codes(demographics_df["MARRIAGE"], MARRIAGE_LABELS)
    mar_c = _map_codes(demographics_df["MARRIAGE"], MARRIAGE_COLLAPSED_MAP)
    age_s = assign_age_bands(demographics_df["AGE"])

    # Preserve documented order even when a code is absent in a given split
    edu_order = list(EDUCATION_LABELS.values()) + sorted(
        set(edu_s.unique()) - set(EDUCATION_LABELS.values())
    )
    edu_c_order = [
        "1: Graduate",
        "2: University",
        "3: High School",
        "0,4,5,6: Others/Undoc.",
    ] + sorted(
        set(edu_c.unique())
        - {"1: Graduate", "2: University", "3: High School", "0,4,5,6: Others/Undoc."}
    )
    mar_order = list(MARRIAGE_LABELS.values()) + sorted(
        set(mar_s.unique()) - set(MARRIAGE_LABELS.values())
    )
    mar_c_order = ["1: Married", "2: Single", "0,3: Others/Undoc."] + sorted(
        set(mar_c.unique()) - {"1: Married", "2: Single", "0,3: Others/Undoc."}
    )
    age_order = list(AGE_BAND_ORDER) + sorted(set(age_s.unique()) - set(AGE_BAND_ORDER))
    sex_order = list(SEX_LABELS.values()) + sorted(set(sex_s.unique()) - set(SEX_LABELS.values()))

    return [
        ("SEX", "raw", sex_s, sex_order),
        ("EDUCATION", "raw", edu_s, edu_order),
        ("EDUCATION_COLLAPSED", "collapsed_sensitivity", edu_c, edu_c_order),
        ("MARRIAGE", "raw", mar_s, mar_order),
        ("MARRIAGE_COLLAPSED", "collapsed_sensitivity", mar_c, mar_c_order),
        ("AGE_BAND", "banded_raw", age_s, age_order),
    ]


def compute_group_metrics(
    y_true: Any,
    y_prob: Any,
    demographics_df: pd.DataFrame,
    *,
    threshold: float,
    split_name: str,
    min_n: int = 100,
    min_pos: int = 20,
    min_neg: int = 20,
) -> pd.DataFrame:
    """Compute subgroup performance & Wilson 95% CIs at the frozen Phase 07 threshold."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = validate_probabilities(y_prob, expected_len=len(yt))
    if len(demographics_df) != len(yt):
        raise ValueError(
            f"Demographic metadata length {len(demographics_df)} != target length {len(yt)}."
        )

    rows: list[dict[str, Any]] = []
    for attr, grouping_type, group_series, ordered_labels in _build_grouping_specs(demographics_df):
        g_vals = group_series.to_numpy()
        for label in ordered_labels:
            mask = g_vals == label
            n = int(mask.sum())
            if n == 0:
                rows.append(
                    {
                        "split": split_name,
                        "attribute": attr,
                        "grouping_type": grouping_type,
                        "group": label,
                        "threshold": round(float(threshold), 4),
                        "n": 0,
                        "n_pos": 0,
                        "n_neg": 0,
                        "share_pct": 0.0,
                        "absent_in_split": True,
                        "small_sample_flag": True,
                        "default_prevalence": None,
                        "prev_ci_low": None,
                        "prev_ci_high": None,
                        "predicted_default_rate": None,
                        "ppr_ci_low": None,
                        "ppr_ci_high": None,
                        "mean_predicted_prob": None,
                        "calibration_gap": None,
                        "accuracy": None,
                        "acc_ci_low": None,
                        "acc_ci_high": None,
                        "precision": None,
                        "prec_ci_low": None,
                        "prec_ci_high": None,
                        "recall_tpr": None,
                        "tpr_ci_low": None,
                        "tpr_ci_high": None,
                        "fpr": None,
                        "fpr_ci_low": None,
                        "fpr_ci_high": None,
                        "fnr": None,
                        "fnr_ci_low": None,
                        "fnr_ci_high": None,
                        "specificity": None,
                        "f1": None,
                        "brier_score": None,
                        "tn": 0,
                        "fp": 0,
                        "fn": 0,
                        "tp": 0,
                    }
                )
                continue

            sub_y = yt[mask]
            sub_p = probs[mask]
            m = compute_classification_metrics(sub_y, sub_p, threshold=threshold)
            n_pos = int(m["actual_positive_count"])
            n_neg = int(n - n_pos)
            pred_pos = int(m["predicted_positive_count"])
            tn, fp, fn, tp = int(m["tn"]), int(m["fp"]), int(m["fn"]), int(m["tp"])

            prev = n_pos / n
            mean_p = float(np.mean(sub_p))
            tpr = tp / n_pos if n_pos > 0 else None
            fnr = fn / n_pos if n_pos > 0 else None
            fpr = fp / n_neg if n_neg > 0 else None
            prec = tp / pred_pos if pred_pos > 0 else None

            prev_lo, prev_hi = wilson_ci(n_pos, n)
            ppr_lo, ppr_hi = wilson_ci(pred_pos, n)
            acc_lo, acc_hi = wilson_ci(tp + tn, n)
            prec_lo, prec_hi = wilson_ci(tp, pred_pos) if pred_pos > 0 else (None, None)
            tpr_lo, tpr_hi = wilson_ci(tp, n_pos) if n_pos > 0 else (None, None)
            fpr_lo, fpr_hi = wilson_ci(fp, n_neg) if n_neg > 0 else (None, None)
            fnr_lo, fnr_hi = wilson_ci(fn, n_pos) if n_pos > 0 else (None, None)

            rows.append(
                {
                    "split": split_name,
                    "attribute": attr,
                    "grouping_type": grouping_type,
                    "group": label,
                    "threshold": round(float(threshold), 4),
                    "n": n,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "share_pct": round((n / len(yt)) * 100.0, 2),
                    "absent_in_split": False,
                    "small_sample_flag": bool(n < min_n or n_pos < min_pos or n_neg < min_neg),
                    "default_prevalence": round(prev, 6),
                    "prev_ci_low": prev_lo,
                    "prev_ci_high": prev_hi,
                    "predicted_default_rate": round(pred_pos / n, 6),
                    "ppr_ci_low": ppr_lo,
                    "ppr_ci_high": ppr_hi,
                    "mean_predicted_prob": round(mean_p, 6),
                    "calibration_gap": round(mean_p - prev, 6),
                    "accuracy": m["accuracy"],
                    "acc_ci_low": acc_lo,
                    "acc_ci_high": acc_hi,
                    "precision": round(prec, 6) if prec is not None else None,
                    "prec_ci_low": prec_lo,
                    "prec_ci_high": prec_hi,
                    "recall_tpr": round(tpr, 6) if tpr is not None else None,
                    "tpr_ci_low": tpr_lo,
                    "tpr_ci_high": tpr_hi,
                    "fpr": round(fpr, 6) if fpr is not None else None,
                    "fpr_ci_low": fpr_lo,
                    "fpr_ci_high": fpr_hi,
                    "fnr": round(fnr, 6) if fnr is not None else None,
                    "fnr_ci_low": fnr_lo,
                    "fnr_ci_high": fnr_hi,
                    "specificity": m["specificity"],
                    "f1": m["f1"],
                    "brier_score": m["brier_score"],
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )
    return pd.DataFrame(rows)


def compute_fairness_disparities(group_df: pd.DataFrame) -> pd.DataFrame:
    """Compute disparity metrics across well-powered groups (`not small_sample_flag`)."""
    rows: list[dict[str, Any]] = []
    for (split_name, attr, gtype), sub in group_df.groupby(
        ["split", "attribute", "grouping_type"], sort=False
    ):
        powered = sub.loc[~sub["small_sample_flag"].astype(bool)].copy()
        excluded_groups = sub.loc[sub["small_sample_flag"].astype(bool), "group"].tolist()
        if len(powered) < 2:
            rows.append(
                {
                    "split": split_name,
                    "attribute": attr,
                    "grouping_type": gtype,
                    "n_powered_groups": int(len(powered)),
                    "powered_groups": "; ".join(powered["group"].tolist()),
                    "excluded_small_or_absent_groups": "; ".join(excluded_groups),
                    "reference_largest_group": (
                        str(powered.sort_values("n", ascending=False)["group"].iloc[0])
                        if len(powered) == 1
                        else None
                    ),
                    "prevalence_diff": None,
                    "demographic_parity_diff": None,
                    "demographic_parity_ratio": None,
                    "equal_opportunity_diff": None,
                    "fpr_diff": None,
                    "fnr_diff": None,
                    "equalized_odds_max_diff": None,
                    "calibration_gap_range": None,
                    "dp_max_group": None,
                    "dp_min_group": None,
                    "tpr_max_group": None,
                    "tpr_min_group": None,
                    "fpr_max_group": None,
                    "fpr_min_group": None,
                }
            )
            continue

        def _span(col: str, frame: pd.DataFrame = powered) -> tuple[float, str, str]:
            vals = frame[col].astype(float)
            i_max = vals.idxmax()
            i_min = vals.idxmin()
            return (
                float(vals.loc[i_max] - vals.loc[i_min]),
                str(frame.loc[i_max, "group"]),
                str(frame.loc[i_min, "group"]),
            )

        prev_diff, _, _ = _span("default_prevalence")
        dp_diff, dp_max_g, dp_min_g = _span("predicted_default_rate")
        tpr_diff, tpr_max_g, tpr_min_g = _span("recall_tpr")
        fpr_diff, fpr_max_g, fpr_min_g = _span("fpr")
        fnr_diff, _, _ = _span("fnr")
        cal_range, _, _ = _span("calibration_gap")

        ppr_max = float(powered["predicted_default_rate"].astype(float).max())
        ppr_min = float(powered["predicted_default_rate"].astype(float).min())
        dp_ratio = (ppr_min / ppr_max) if ppr_max > 0 else None

        ref_group = str(powered.sort_values("n", ascending=False)["group"].iloc[0])
        rows.append(
            {
                "split": split_name,
                "attribute": attr,
                "grouping_type": gtype,
                "n_powered_groups": int(len(powered)),
                "powered_groups": "; ".join(powered["group"].tolist()),
                "excluded_small_or_absent_groups": "; ".join(excluded_groups),
                "reference_largest_group": ref_group,
                "prevalence_diff": round(prev_diff, 6),
                "demographic_parity_diff": round(dp_diff, 6),
                "demographic_parity_ratio": round(dp_ratio, 6) if dp_ratio is not None else None,
                "equal_opportunity_diff": round(tpr_diff, 6),
                "fpr_diff": round(fpr_diff, 6),
                "fnr_diff": round(fnr_diff, 6),
                "equalized_odds_max_diff": round(max(tpr_diff, fpr_diff), 6),
                "calibration_gap_range": round(cal_range, 6),
                "dp_max_group": dp_max_g,
                "dp_min_group": dp_min_g,
                "tpr_max_group": tpr_max_g,
                "tpr_min_group": tpr_min_g,
                "fpr_max_group": fpr_max_g,
                "fpr_min_group": fpr_min_g,
            }
        )
    return pd.DataFrame(rows)
