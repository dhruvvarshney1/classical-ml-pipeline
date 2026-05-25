"""
tune.py - Hyperparameter Tuning Module
=======================================
Plugs into the Polestar Analytics AQI pipeline (scripts/ directory).

Supports:
  - GridSearchCV   : exhaustive grid search
  - RandomizedSearchCV : random sampling (faster for large grids)
  - Bayesian optimisation via scikit-optimize (optional, falls back gracefully)

Usage (standalone):
    from scripts.tune import HyperparameterTuner
    tuner = HyperparameterTuner(algo='ridge')
    best_params, best_score = tuner.tune(X_train, y_train)
    tuner.print_results()
    tuner.save_results()          # → logs/tuning_results.csv

Usage (inside AQIPipeline):
    pipeline.tune_models()        # see main.py integration notes at bottom
"""

from __future__ import annotations

import os
import warnings
import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold
from sklearn.metrics import make_scorer, mean_squared_error

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default parameter grids — one entry per MODEL_LIST key from model.py
# ---------------------------------------------------------------------------
DEFAULT_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "linear": {},          # No tunable hyperparameters
    "ridge": {
        "alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
    },
    "lasso": {
        "alpha": [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "max_iter": [1000, 5000, 10000],
    },
}

# Scoring metric used for CV (negative RMSE → higher is better for sklearn)
RMSE_SCORER = make_scorer(
    lambda y_true, y_pred: -np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=True,
)

# Registry mirrors model.py MODEL_LIST so both stay in sync
MODEL_REGISTRY: dict[str, type] = {
    "linear": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
}


# ---------------------------------------------------------------------------
# HyperparameterTuner
# ---------------------------------------------------------------------------
class HyperparameterTuner:
    """
    Wraps GridSearchCV / RandomizedSearchCV to integrate cleanly with the
    existing AQI pipeline.

    Parameters
    ----------
    algo : str
        One of {'linear', 'ridge', 'lasso'} — matches MODEL_LIST in model.py.
    method : str
        'grid'       → GridSearchCV (exhaustive)
        'random'     → RandomizedSearchCV (fast sampling)
        'bayesian'   → BayesSearchCV via scikit-optimize (falls back to 'grid'
                        when scikit-optimize is not installed)
    cv : int
        Number of cross-validation folds (default 5).
    scoring : str or callable
        Sklearn scoring string or custom scorer (default: neg_root_mean_squared_error).
    n_iter : int
        Iterations for 'random'/'bayesian' search (ignored for 'grid').
    random_state : int
        Reproducibility seed.
    param_grid : dict | None
        Override the default grid for `algo`.  Pass {} to skip tuning.
    n_jobs : int
        Parallel jobs (-1 = all cores).
    verbose : int
        Sklearn CV verbosity level.
    log_dir : str
        Directory for saving tuning logs.
    """

    def __init__(
        self,
        algo: str = "ridge",
        method: str = "grid",
        cv: int = 5,
        scoring: Any = RMSE_SCORER,
        n_iter: int = 20,
        random_state: int = 42,
        param_grid: dict | None = None,
        n_jobs: int = -1,
        verbose: int = 0,
        log_dir: str = "logs",
    ) -> None:
        if algo not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown algo '{algo}'. Choose from: {list(MODEL_REGISTRY)}"
            )

        self.algo = algo
        self.method = method
        self.cv = cv
        self.scoring = scoring
        self.n_iter = n_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.log_dir = log_dir

        # Use caller-supplied grid or fall back to built-in defaults
        self.param_grid: dict = (
            param_grid if param_grid is not None else DEFAULT_PARAM_GRIDS.get(algo, {})
        )

        # Results populated after .tune()
        self.best_params_: dict = {}
        self.best_score_: float = float("-inf")
        self.cv_results_: pd.DataFrame | None = None
        self.search_: GridSearchCV | RandomizedSearchCV | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tune(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> tuple[dict, float]:
        """
        Run hyperparameter search on the supplied training data.

        Returns
        -------
        best_params : dict
            Best hyperparameter combination found.
        best_score : float
            Best mean CV score (higher is better — positive RMSE for display).
        """
        estimator = MODEL_REGISTRY[self.algo]()
        cv_splitter = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

        # Skip tuning when no grid provided (e.g. LinearRegression)
        if not self.param_grid:
            logger.info(
                "[%s] No hyperparameter grid defined — fitting with defaults.", self.algo
            )
            estimator.fit(X_train, y_train)
            self.best_params_ = {}
            self.best_score_ = float("nan")
            return self.best_params_, self.best_score_

        logger.info(
            "[%s] Starting %s search  |  cv=%d  |  grid size=%d",
            self.algo,
            self.method,
            self.cv,
            self._grid_size(),
        )

        search = self._build_search(estimator, cv_splitter)
        search.fit(X_train, y_train)

        self.search_ = search
        self.best_params_ = search.best_params_
        # Convert negative-RMSE back to positive RMSE for readability
        self.best_score_ = abs(search.best_score_)
        self.cv_results_ = pd.DataFrame(search.cv_results_)

        logger.info(
            "[%s] Best params : %s", self.algo, self.best_params_
        )
        logger.info(
            "[%s] Best CV RMSE: %.4f", self.algo, self.best_score_
        )

        return self.best_params_, self.best_score_

    def get_best_estimator(self):
        """Return a freshly instantiated estimator initialised with best_params_."""
        if not self.best_params_ and self.algo != "linear":
            raise RuntimeError("Call .tune() before .get_best_estimator().")
        return MODEL_REGISTRY[self.algo](**self.best_params_)

    def print_results(self, top_n: int = 10) -> None:
        """Pretty-print the top N CV results sorted by mean test score."""
        if self.cv_results_ is None:
            logger.warning("No CV results available. Run .tune() first.")
            return

        cols = [c for c in self.cv_results_.columns if c.startswith("param_")] + [
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        ]
        display = (
            self.cv_results_[cols]
            .copy()
            .sort_values("rank_test_score")
            .head(top_n)
            .reset_index(drop=True)
        )
        # Convert negative scorer back to positive RMSE for display
        display["mean_test_score"] = display["mean_test_score"].abs()
        display.rename(
            columns={"mean_test_score": "CV_RMSE", "std_test_score": "CV_std"},
            inplace=True,
        )

        sep = "-" * 60
        print(f"\n{sep}")
        print(f"  Tuning Results — {self.algo.upper()}  (top {top_n})")
        print(sep)
        print(display.to_string(index=False))
        print(f"\n  ✓ Best params : {self.best_params_}")
        print(f"  ✓ Best CV RMSE: {self.best_score_:.4f}")
        print(sep)

    def save_results(self, filename: str | None = None) -> str:
        """
        Append tuning results to a CSV log (mirrors ModelTracker's log pattern).

        Returns
        -------
        str
            Path to the written CSV file.
        """
        os.makedirs(self.log_dir, exist_ok=True)
        filename = filename or os.path.join(self.log_dir, "tuning_results.csv")

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "algo": self.algo,
            "method": self.method,
            "cv_folds": self.cv,
            "best_cv_rmse": round(self.best_score_, 6) if self.best_score_ == self.best_score_ else None,
            "best_params": str(self.best_params_),
            "grid_size": self._grid_size(),
            "n_iter": self.n_iter if self.method != "grid" else "all",
        }

        df_row = pd.DataFrame([row])
        if os.path.exists(filename):
            df_row.to_csv(filename, mode="a", header=False, index=False)
        else:
            df_row.to_csv(filename, index=False)

        logger.info("Tuning results saved → %s", filename)
        return filename

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_search(
        self, estimator, cv_splitter
    ) -> GridSearchCV | RandomizedSearchCV:
        """Instantiate the correct search object based on self.method."""
        common_kwargs = dict(
            estimator=estimator,
            param_grid=self.param_grid,
            scoring=self.scoring,
            cv=cv_splitter,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            return_train_score=False,
        )

        if self.method == "grid":
            return GridSearchCV(**common_kwargs)

        if self.method == "random":
            # RandomizedSearchCV uses param_distributions, not param_grid
            return RandomizedSearchCV(
                estimator=estimator,
                param_distributions=self.param_grid,
                n_iter=self.n_iter,
                scoring=self.scoring,
                cv=cv_splitter,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                random_state=self.random_state,
                return_train_score=False,
            )

        if self.method == "bayesian":
            return self._build_bayesian_search(estimator, cv_splitter)

        raise ValueError(
            f"Unknown method '{self.method}'. Choose from: 'grid', 'random', 'bayesian'."
        )

    def _build_bayesian_search(self, estimator, cv_splitter):
        """Attempt BayesSearchCV; falls back to GridSearchCV if skopt missing."""
        try:
            from skopt import BayesSearchCV  # type: ignore
            from skopt.space import Real, Integer  # type: ignore  # noqa: F401

            # Convert list-based grid to skopt search spaces
            search_spaces = {}
            for param, values in self.param_grid.items():
                if all(isinstance(v, (int, np.integer)) for v in values):
                    search_spaces[param] = Integer(min(values), max(values))
                else:
                    search_spaces[param] = Real(
                        float(min(values)), float(max(values)), prior="log-uniform"
                    )

            logger.info("[%s] Using BayesSearchCV (scikit-optimize).", self.algo)
            return BayesSearchCV(
                estimator=estimator,
                search_spaces=search_spaces,
                n_iter=self.n_iter,
                scoring=self.scoring,
                cv=cv_splitter,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                random_state=self.random_state,
            )

        except ImportError:
            logger.warning(
                "scikit-optimize not installed. Falling back to GridSearchCV. "
                "Install with: pip install scikit-optimize"
            )
            return GridSearchCV(
                estimator=estimator,
                param_grid=self.param_grid,
                scoring=self.scoring,
                cv=cv_splitter,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                return_train_score=False,
            )

    def _grid_size(self) -> int:
        """Total number of combinations in param_grid."""
        if not self.param_grid:
            return 0
        size = 1
        for values in self.param_grid.values():
            size *= len(values)
        return size


# ---------------------------------------------------------------------------
# Convenience function — tune all models in MODEL_REGISTRY at once
# ---------------------------------------------------------------------------
def tune_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: str = "grid",
    cv: int = 5,
    n_iter: int = 20,
    custom_grids: dict[str, dict] | None = None,
    save: bool = True,
    log_dir: str = "logs",
) -> dict[str, dict]:
    """
    Tune every model in MODEL_REGISTRY and return a summary dict.

    Parameters
    ----------
    X_train, y_train : array-like
        Training features and target.
    method : str
        'grid', 'random', or 'bayesian'.
    cv : int
        Cross-validation folds.
    n_iter : int
        Iterations for random/bayesian search.
    custom_grids : dict | None
        Override per-algo grids, e.g. {'ridge': {'alpha': [0.1, 1.0]}}.
    save : bool
        If True, append results to logs/tuning_results.csv.
    log_dir : str
        Directory for tuning log CSV.

    Returns
    -------
    dict
        {algo: {'best_params': {...}, 'best_cv_rmse': float}}
    """
    custom_grids = custom_grids or {}
    summary: dict[str, dict] = {}

    for algo in MODEL_REGISTRY:
        grid = custom_grids.get(algo, None)
        tuner = HyperparameterTuner(
            algo=algo,
            method=method,
            cv=cv,
            n_iter=n_iter,
            param_grid=grid,
            log_dir=log_dir,
        )
        best_params, best_score = tuner.tune(X_train, y_train)
        tuner.print_results()
        if save:
            tuner.save_results()

        summary[algo] = {
            "best_params": best_params,
            "best_cv_rmse": round(best_score, 4) if best_score == best_score else None,
            "tuner": tuner,
        }

    # Print comparison table
    _print_summary_table(summary)
    return summary


def _print_summary_table(summary: dict) -> None:
    rows = []
    for algo, info in summary.items():
        rows.append(
            {
                "Model": algo,
                "Best CV RMSE": info["best_cv_rmse"],
                "Best Params": str(info["best_params"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("Best CV RMSE")
    sep = "=" * 70
    print(f"\n{sep}")
    print("  Tuning Summary — All Models")
    print(sep)
    print(df.to_string(index=False))
    print(sep)


# ---------------------------------------------------------------------------
# Script entry-point — quick smoke-test with synthetic data
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import make_regression

    print("=== tune.py smoke test ===")
    X, y = make_regression(n_samples=300, n_features=10, noise=30, random_state=42)

    # Single-model demo
    tuner = HyperparameterTuner(algo="ridge", method="grid", cv=5)
    best_params, best_rmse = tuner.tune(X, y)
    tuner.print_results()

    # All-models demo
    summary = tune_all_models(X, y, method="random", n_iter=15, save=False)
    print("\nDone. Best params per model:")
    for algo, info in summary.items():
        print(f"  {algo}: {info['best_params']}  →  CV RMSE {info['best_cv_rmse']}")
