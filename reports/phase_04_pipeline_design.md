# Phase 04 — Preprocessing Pipeline Design

**Modules:** `src/preprocessing/splitting.py`, `src/preprocessing/transformers.py`, `src/preprocessing/pipelines.py`, `src/preprocessing/prepare.py`  
**Configuration:** [configs/preprocessing.json](../configs/preprocessing.json) *(stdlib JSON — no extra PyYAML dependency)*

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    A["Validated CSV<br/>(30,000 x 25, SHA-256 verified)"] --> B["Role Separation<br/>(exclude ID | isolate 4 demographics | separate y)"]
    B --> C["Two-Stage Stratified Split (70 / 15 / 15, seed=42)<br/>Train 21,000 | Validation 4,500 | Test 4,500 (Quarantined)"]
    C --> D["Stateless CreditFeatureEngineer<br/>(19 raw + 24 engineered = 43 cols; NaN for denom <= 0)"]
    D --> E1["Config A: Logistic Regression Pipeline<br/>(fit on X_train ONLY -> 101 cols)"]
    D --> E2["Config B: Tree-Based Pipeline<br/>(fit on X_train ONLY -> 43 cols unscaled)"]
    C --> F["Separate Fairness Slices<br/>(fairness_train/validation/test.csv)"]
```

## 2. Configuration A — Logistic Regression (`build_logreg_preprocessing_pipeline`)

1. **`pay_status_ohe` (`PAY_0`, `PAY_2`–`PAY_6`, 6 cols → 64 cols):**  
   `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`  
   *Why:* Preserves non-monotonic risk (`-2`, `-1`, `0`) and handles unseen future status codes (e.g., code `9`) without crashing.
2. **`skewed_monetary` (21 cols):** `BILL_AMT1..6`, `PAY_AMT1..6`, `avg_bill_amt`, `max_bill_amt`, `min_bill_amt`, `bill_amt_range`, `avg_pay_amt`, `max_pay_amt`, `pay_amt_std`, `bill_amt_mom_change_latest`, `pay_amt_mom_change_latest`.  
   `SimpleImputer(strategy="median")` → `SignedLog1pTransformer()` (`sign(x)*log1p(|x|)`) → `StandardScaler()`
3. **`clipped_ratios` (2 cols):** `lagged_pay_to_bill_mean`, `total_pay_to_bill_ratio`.  
   `SimpleImputer(strategy="median")` → `TrainQuantileClipper(lower_quantile=0.0, upper_quantile=0.99)` → `StandardScaler()`  
   *Verified train-only bounds (smoke check on `X_train` only):* `lagged_pay_to_bill_mean` → `[0.0, 1.5]`; `total_pay_to_bill_ratio` → `[0.0, 2.643213]`.
4. **`standard_numeric` (14 cols):** `LIMIT_BAL`, `utilization_m1`, `avg_utilization`, `bill_amt_trend_apr_to_sep`, `pay_amt_trend_apr_to_sep`, discrete counts (`0..6` / `0..8`), and binary flags (`{0, 1}`).  
   `SimpleImputer(strategy="median")` → `StandardScaler()`

- **Total emitted columns:** **`101`** (`64 + 21 + 2 + 14`). Zero `NaN`, zero `inf` across train, validation, and test.

## 3. Configuration B — Tree-Based Models (`build_tree_preprocessing_pipeline`)

1. **`pay_status` (`PAY_0`, `PAY_2`–`PAY_6`):** `SimpleImputer(strategy="most_frequent")` (default `pay_encoding="ordinal_int"`; `"onehot"` toggle available for Phase 05 CV comparison).
2. **`numeric_unscaled` (37 cols):** `SimpleImputer(strategy="median")` — **no scaling, no log transform, no quantile clipping**.

- **Total emitted columns:** **`43`** (`6 + 37`). Zero `NaN`, zero `inf` across train, validation, and test.

## 4. Dual Integration Modes (Phase 05 & Future Streamlit App)

Both builders expose two explicit flags so Phase 05 can cleanly ablate **raw 19 vs. engineered 43** and feed raw 19-column input straight into one serialized `sklearn.Pipeline` (eliminating training/serving skew):
- `include_engineered: bool = True | False`
- `from_raw_19: bool = True | False` (verified `np.allclose` between `from_raw_19=True` and pre-exported `43`-column `X_validation.csv`!).

## 5. Custom Transformers (`src/preprocessing/transformers.py`)

- **`SignedLog1pTransformer`:** Stateless, invertible, handles negative credit balances and negative month-over-month differences symmetrically; implements `get_feature_names_out()` and `check_is_fitted()`.
- **`TrainQuantileClipper`:** Learns per-column lower/upper quantile bounds strictly inside `fit(X_train)` and applies fixed bounds inside `transform(X)`. Never inspects validation or test distributions.
