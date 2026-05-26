# ML Pipeline — Full Audit Report

## Summary

Seven files were audited: `preprocessing.py`, `loader.py`, `model.py`, `tune.py`,
`eval.py`, `utils.py`, `visualize.py`.  The pipeline has significant data-leakage
bugs, missing infrastructure (config, logger, main), architectural weaknesses, and
several silent logical errors that silently corrupt metrics without raising exceptions.
Every issue is documented below with root cause, impact, and fix.

---

## SECTION 1 — CRITICAL DATA LEAKAGE BUGS

### Bug 1 — `drop_missing` re-analyzes test data during `transform()`

**File:** `preprocessing.py` — `transform()` / `drop_missing()`

**What is wrong:**
`transform()` calls `drop_missing(df, thresh=self.drop_missing_thresh)` directly on
the test dataframe.  `drop_missing` recalculates null fractions from the passed
dataframe, so different columns may be dropped from the test set than were dropped
from the training set.

**Why it is wrong:**
The set of columns to drop must be fixed at fit time using only training data.  If
test data is used to decide which columns to drop, the column schema of X_test can
differ from X_train, causing either silent column-alignment errors or a crash.

**Impact:**
Schema mismatch between train and test.  Models trained on N columns may receive
M≠N columns at inference, silently producing wrong predictions or crashing.

**Fix:**
Store `self.dropped_columns_: list` during `fit_transform`.  In `transform()`,
drop only those stored column names instead of re-running the null-fraction analysis.

---

### Bug 2 — Outlier imputation uses test-set median (leakage)

**File:** `preprocessing.py` — `apply_outliers(method="impute")`

**What is wrong:**
```python
median = df[col].median()   # df here is test data during transform()
df.loc[..., col] = median
```
The median used to replace outliers is computed from whichever dataframe is passed
in, not from the training distribution.

**Why it is wrong:**
Any statistic (mean, median, std) used to impute must be learned from training data
only and stored, then reapplied to test data unchanged.

**Impact:**
The test set is imputed with its own median, which leaks test-set distributional
information into the imputed values.  Evaluation metrics are optimistically biased.

**Fix:**
Store `training_medians_` per column during `fit_outliers`.  Use stored median in
`apply_outliers` for both train and test paths.

---

### Bug 3 — `numeric_columns_` captured before `drop_missing` executes

**File:** `preprocessing.py` — `fit_transform()`

**What is wrong:**
```python
self.numeric_columns_ = df.select_dtypes(include=["number"]).columns.tolist()
# ... drop_missing() runs next and may remove some of these columns
```

**Why it is wrong:**
`numeric_columns_` may contain column names that are subsequently dropped.
Downstream code using `numeric_columns_` will reference non-existent columns.

**Fix:**
Capture `numeric_columns_` after all dropping is complete.

---

### Bug 4 — Log transform in `loader.py` has no inverse-transform path

**File:** `loader.py` — `feature_target_split(transform="log")`

**What is wrong:**
`np.log1p(y)` is applied but the transformed flag is never stored.  After training,
model predictions are in log-scale and must be passed through `np.expm1` before
evaluation or reporting.  Nothing enforces or documents this.

**Why it is wrong:**
If predictions are evaluated against `y_true` (original scale) while `y_pred` is
still in log-scale, every regression metric (MAE, RMSE, R2) is meaningless and
deceptively small.

**Fix:**
Store `self.target_transform` on the loader instance and expose
`inverse_transform_target(y)` so the pipeline can round-trip correctly.

---

## SECTION 2 — MISSING INFRASTRUCTURE

### Issue 5 — `config.py` does not exist

**Files affected:** `tune.py`, `utils.py`

`tune.py` imports `DEFAULT_CV_FOLDS`, `DEFAULT_PARAM_GRIDS`, `LOGS_DIR`,
`RANDOM_STATE`, `REGRESSION_MODELS` from `config`.  `utils.py` imports `LOGS_DIR`
from `config`.  Neither file exists, so the entire pipeline fails on import.

**Fix:** Create a comprehensive `config.py` using dataclasses.

---

### Issue 6 — `logger.py` does not exist

**Files affected:** `tune.py`

`tune.py` calls `setup_logger(__name__)` imported from `logger`.  File does not
exist.  All modules use raw `print()` everywhere else, producing no structured logs.

**Fix:** Create `logger.py` with rotating file handler, console handler, and a
`get_logger(name)` factory used by every module.

---

### Issue 7 — No `main.py` entry point

There is no orchestration script.  The pipeline cannot be run end-to-end.  Stages
(load → preprocess → train → tune → evaluate → visualize → save) are scattered
across independent files with no coordinator.

**Fix:** Create `main.py` that initialises config, sets random seeds, runs every
stage with timing, handles exceptions, and saves a run summary JSON.

---

## SECTION 3 — ARCHITECTURAL ISSUES

### Issue 8 — All hardcoded values scattered across modules

`visualize.py` hardcodes `FIGURES_DIR = "reports/figures"`.  `loader.py` hardcodes
`test_size=0.2`, `random_state=42`.  No single place controls pipeline behaviour.

**Fix:** Every literal path, threshold, and constant moves to `config.py`.

---

### Issue 9 — `model.py` only exposes four linear models

The `REGRESSION_MODELS` registry contains only `LinearRegression`, `Ridge`,
`Lasso`, `ElasticNet`.  Tree-based models (RandomForest, GradientBoosting,
XGBoost-compatible interface) are absent.  Linear-only models are inappropriate for
many real-world datasets and routinely underfit.

**Fix:** Add `RandomForestRegressor` and `GradientBoostingRegressor` to the
registry.  Keep the registry as the single source of truth shared by `model.py` and
`tune.py`.

---

### Issue 10 — `tune.py` RMSE scorer uses anonymous lambda

```python
RMSE_SCORER = make_scorer(lambda y_true, y_pred: -np.sqrt(...), greater_is_better=True)
```
`make_scorer` wraps the function and negates it again when `greater_is_better=True`
is set, but because we already return a negative value this double-negation makes
the scorer incorrect (maximizing positive RMSE instead of minimizing it) in some
sklearn versions.  Anonymous lambdas also cannot be pickled, breaking parallel jobs
(`n_jobs=-1`).

**Fix:** Use a named function decorated with `make_scorer(..., greater_is_better=False)`.

---

### Issue 11 — `get_best_estimator` guard is broken

```python
if not self.best_params_ and self.algo != "linear":
    raise RuntimeError(...)
```
An empty dict `{}` is falsy in Python.  `LinearRegression` legitimately has no
tunable hyperparameters and returns `{}`.  For other models, the guard never fires
if they also happen to return `{}` (e.g. after a failed search), allowing a silently
wrong default estimator to be used.

**Fix:** Track `self._tuned: bool` as an explicit flag set after `.tune()` completes.

---

### Issue 12 — `Preprocessor` has no `fit` / `transform` split; only `fit_transform`

The class was designed correctly (separate `fit_transform` and `transform`) but
nothing prevents a caller from invoking `fit_transform(X_test)`.  There is no
`is_fitted_` guard on `transform()`.

**Fix:** Add `self.is_fitted_: bool` and raise `NotFittedError` in `transform()` if
called before fitting.

---

### Issue 13 — `eval.py` missing Explained Variance metric

`eval_reg` returns MAE, MAPE, MSE, RMSE, R2, Adjusted R2 but omits
`explained_variance_score`, which gives additional diagnostic insight separate from
R2 when predictions have a systematic bias offset.

**Fix:** Add `explained_variance_score` to `eval_reg`.

---

### Issue 14 — `visualize.py` `FIGURES_DIR` is a module-level constant

Hardcoded at module level; cannot be overridden without editing source.  No
integration with any config system.

**Fix:** Pass `figures_dir` to `Visualizer.__init__` with a default pulled from
`config.py`.

---

### Issue 15 — `utils.py` `clear_history` uses `input()` (blocks automation)

`input(...)` in a production pipeline hangs non-interactive runs (CI, scheduled
jobs, Docker containers).

**Fix:** Remove interactive prompt; require `confirm=False` explicitly for automated
deletion.

---

### Issue 16 — No random seed initialisation

No file calls `np.random.seed`, `random.seed`, or sets `PYTHONHASHSEED`.  Even with
`random_state=42` inside individual classes, global numpy RNG is not seeded.

**Fix:** `main.py` calls a central `seed_everything(seed)` that seeds numpy,
random, and os.environ["PYTHONHASHSEED"].

---

## SECTION 4 — PERFORMANCE ISSUES

### Issue 17 — Redundant `.copy()` calls in inner loops

`_apply_imputers`, `_transform_labels`, `_scale`, `_encode` each call `df.copy()`
even when mutations are always assigned back.  This doubles memory usage for wide
dataframes.

**Fix:** Reduce to a single `.copy()` at the entry point of `fit_transform` and
`transform`; internal helpers mutate in place.

---

### Issue 18 — `detect_outliers_iqr` recomputes Q1/Q3 independently from `fit_outliers`

Two separate IQR calculation paths exist.  If outlier bounds have already been
fitted, they should be reused rather than recomputed.

**Fix:** `detect_outliers_iqr` reads from `self.outlier_bounds_` if available.

---

## SECTION 5 — REPRODUCIBILITY ISSUES

### Issue 19 — `KFold` in `tune.py` not seeded from central config

`KFold(shuffle=True, random_state=self.random_state)` is correct, but
`self.random_state` defaults to `RANDOM_STATE` from config (which didn't exist).
Once config is created this is resolved, but must be verified.

---

## SECTION 6 — ML QUALITY ISSUES

### Issue 20 — No feature selection step

The pipeline offers no mechanism to remove zero-variance features or highly
correlated feature pairs before training.  Multicollinear features inflate
coefficient variance for Ridge/Lasso and waste splits in tree models.

**Fix:** Add optional `VarianceThreshold` and correlation-based feature drop to
`preprocessing.py`, controlled by config flags.

---

### Issue 21 — One-hot encoding with `drop_first=False` (default) introduces multicollinearity

For linear models, keeping all dummy columns is redundant (perfect collinearity in
intercept models).

**Fix:** Default `drop_first=True` for linear models, exposed via config.

---

## CHANGES IMPLEMENTED

All issues above are resolved in the revamped codebase.  See individual files for
inline comments referencing each bug number.
