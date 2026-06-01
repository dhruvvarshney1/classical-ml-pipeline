from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.metrics import make_scorer, mean_squared_error

from config import CFG, DEFAULT_PARAM_GRIDS, REGRESSION_MODELS, CLASSIFICATION_MODELS, RANDOM_STATE
from logger import get_logger

warnings.filterwarnings("ignore")

logger = get_logger(__name__)

DEFAULT_CV_FOLDS: int = CFG.tuning.cv_folds
MODEL_REGISTRY:   dict[str, type] = CLASSIFICATION_MODELS if CFG.evaluation.task == "classification" else REGRESSION_MODELS

def _neg_rmse(y_true, y_pred) -> float:
    """Return negative RMSE (higher = better, consistent with sklearn convention)."""
    return -float(np.sqrt(mean_squared_error(y_true, y_pred)))


RMSE_SCORER = make_scorer(_neg_rmse, greater_is_better=True)


def _default_scoring() -> Any:
    if CFG.evaluation.task == "classification":
        return "f1_weighted"
    return RMSE_SCORER


# =============================================================================
# HYPERPARAMETER TUNER
# =============================================================================

class HyperparameterTuner:
    """
    Generic hyperparameter search wrapper.
    Supports GridSearchCV, RandomizedSearchCV, and optionally BayesSearchCV
    (requires scikit-optimize).
    """

    def __init__(
        self,
        algo: str | None = None,
        method: str | None = None,
        cv: int | None = None,
        scoring: Any | None = None,
        n_iter: int | None = None,
        random_state: int | None = None,
        param_grid: dict | None = None,
        n_jobs: int | None = None,
        verbose: int | None = None,
        log_dir: str | Path | None = None,
        time_series: bool | None = None,
    ) -> None:
        cfg = CFG.tuning

        self.algo         = algo         or CFG.model.algo_key
        self.method       = method       or cfg.method
        self.cv           = cv           if cv is not None else cfg.cv_folds
        self.scoring      = scoring if scoring is not None else _default_scoring()
        self.n_iter       = n_iter       if n_iter is not None else cfg.n_iter
        self.random_state = random_state if random_state is not None else cfg.random_state
        self.n_jobs       = n_jobs       if n_jobs is not None else cfg.n_jobs
        self.verbose      = verbose      if verbose is not None else cfg.verbose
        self.log_dir      = Path(log_dir) if log_dir else CFG.artifacts.tuning_log_path.parent
        self.time_series  = time_series  if time_series is not None else cfg.time_series

        if self.algo not in MODEL_REGISTRY:
            fallback = next(iter(MODEL_REGISTRY))
            logger.warning(
                "algo_key '%s' is not valid for task '%s'. "
                "Available: %s. Falling back to '%s'.",
                self.algo, CFG.evaluation.task, list(MODEL_REGISTRY.keys()), fallback,
            )
            self.algo = fallback

        self.param_grid = (
            param_grid
            if param_grid is not None
            else DEFAULT_PARAM_GRIDS.get(self.algo, {})
        )

        self.best_params_: dict = {}
        self.best_score_:  float = float("nan")
        self.cv_results_:  pd.DataFrame | None = None
        self.search_:      Any = None
        self._tuned:       bool = False 

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def tune(self, X_train, y_train) -> tuple[dict, float]:
        """
        Run hyperparameter search on training data.
        """
        if len(X_train) == 0:
            raise ValueError("Empty training data.")

        # Handle target log transformation on validation folds natively
        if CFG.data.target_transform == "log1p":
            logger.info("[%s] Target transform 'log1p' detected. Transforming y_train for tuning.", self.algo)
            y_train = np.log1p(y_train)

        estimator   = MODEL_REGISTRY[self.algo]()
        if self.time_series:
            cv_splitter = TimeSeriesSplit(n_splits=self.cv)
        elif CFG.evaluation.task == "classification":
            cv_splitter = StratifiedKFold(
                n_splits=self.cv,
                shuffle=True,
                random_state=self.random_state,
            )
        else:
            cv_splitter = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

        if not self.param_grid:
            logger.info("[%s] No parameter grid. Fitting default estimator.", self.algo)
            estimator.fit(X_train, y_train)
            self.search_ = estimator
            self._tuned  = True
            return self.best_params_, self.best_score_

        logger.info(
            "[%s] Starting %s search | CV=%d | Grid size=%d",
            self.algo, self.method, self.cv, self._grid_size(),
        )

        search = self._build_search(estimator, cv_splitter)
        search.fit(X_train, y_train)

        self.search_       = search
        self.best_params_  = search.best_params_
        if CFG.evaluation.task == "classification":
            self.best_score_ = float(search.best_score_)
        else:
            # CV scores are returned as negative value by Scorer rules -> negate to evaluate as positive
            self.best_score_ = -search.best_score_
        self.cv_results_   = pd.DataFrame(search.cv_results_)
        self._tuned        = True

        logger.info("[%s] Best Params : %s", self.algo, self.best_params_)
        logger.info("[%s] Best CV score: %.4f", self.algo, self.best_score_)

        return self.best_params_, self.best_score_

    def get_best_estimator(self):
        """
        Return an unfitted estimator initialised with the best hyperparameters.
        """
        if not self._tuned:
            raise RuntimeError("Call .tune() before .get_best_estimator().")
        return MODEL_REGISTRY[self.algo](**self.best_params_)

    def print_results(self, top_n: int = 10) -> None:
        """Print a formatted table of the top CV results."""
        if self.cv_results_ is None:
            logger.warning("No CV results available.")
            return

        param_cols = [c for c in self.cv_results_.columns if c.startswith("param_")]
        display = (
            self.cv_results_[param_cols + ["mean_test_score", "std_test_score", "rank_test_score"]]
            .copy()
            .sort_values("rank_test_score")
            .head(top_n)
            .reset_index(drop=True)
        )
        if CFG.evaluation.task != "classification":
            display["mean_test_score"] = -display["mean_test_score"]
        display.rename(
            columns={"mean_test_score": "CV_SCORE", "std_test_score": "CV_STD"},
            inplace=True,
        )

        sep = "-" * 60
        print(f"\n{sep}")
        print(f"Tuning Results — {self.algo.upper()}")
        print(sep)
        print(display.to_string(index=False))
        print(f"\nBest Params : {self.best_params_}")
        print(f"Best CV Score: {self.best_score_:.4f}")
        print(sep)

    def save_results(self, filename: str | Path | None = None) -> str:
        """Append this run's result to the tuning CSV log."""
        path = Path(filename) if filename else (self.log_dir / "tuning_results.csv")
        path.parent.mkdir(parents=True, exist_ok=True)

        best_score_val = (
            round(self.best_score_, 6)
            if self.best_score_ == self.best_score_ 
            else None
        )

        row = {
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "algo":         self.algo,
            "method":       self.method,
            "cv_folds":     self.cv,
            "best_cv_score": best_score_val,
            "best_params":  str(self.best_params_),
            "grid_size":    self._grid_size(),
            "n_iter":       self.n_iter if self.method != "grid" else "all",
        }

        df_row = pd.DataFrame([row])

        if path.exists():
            df_existing = pd.read_csv(path)
            df_combined = pd.concat([df_existing, df_row], ignore_index=True)
        else:
            df_combined = df_row

        df_combined.to_csv(path, index=False)
        logger.info("Tuning results saved -> %s", path)
        return str(path)

    # =========================================================================
    # PRIVATE — SEARCH BUILDERS
    # =========================================================================

    def _build_search(self, estimator, cv_splitter):
        common = dict(
            estimator=estimator,
            scoring=self.scoring,
            cv=cv_splitter,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            return_train_score=False,
        )

        if self.method == "grid":
            return GridSearchCV(param_grid=self.param_grid, **common)

        if self.method == "random":
            return RandomizedSearchCV(
                param_distributions=self.param_grid,
                n_iter=self.n_iter,
                random_state=self.random_state,
                **common,
            )

        if self.method == "bayesian":
            return self._build_bayesian_search(estimator, cv_splitter)

        raise ValueError(f"Unknown tuning method '{self.method}'.")

    def _build_bayesian_search(self, estimator, cv_splitter):
        try:
            from skopt import BayesSearchCV
            from skopt.space import Real, Integer, Categorical

            search_spaces: dict = {}
            for param, values in self.param_grid.items():
                if all(isinstance(v, (int, np.integer)) for v in values):
                    search_spaces[param] = Integer(min(values), max(values))
                elif all(isinstance(v, (float, int, np.floating)) for v in values):
                    search_spaces[param] = Real(
                        float(min(values)), float(max(values)), prior="log-uniform"
                    )
                else:
                    search_spaces[param] = Categorical(values)

            logger.info("[%s] Using BayesSearchCV.", self.algo)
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
            logger.warning("scikit-optimize not installed. Falling back to GridSearchCV.")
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
        if not self.param_grid:
            return 0
        size = 1
        for values in self.param_grid.values():
            size *= len(values)
        return size


# =============================================================================
# TUNE ALL MODELS
# =============================================================================

def tune_all_models(
    X_train,
    y_train,
    method: str | None = None,
    cv: int | None = None,
    n_iter: int | None = None,
    custom_grids: dict | None = None,
    save: bool = True,
    time_series: bool = False,
) -> dict[str, dict]:
    """
    Run hyperparameter search for every model in MODEL_REGISTRY.
    """
    cfg         = CFG.tuning
    method      = method or cfg.method
    cv          = cv     if cv is not None else cfg.cv_folds
    n_iter      = n_iter if n_iter is not None else cfg.n_iter
    custom_grids = custom_grids or {}

    summary: dict[str, dict] = {}

    for algo in MODEL_REGISTRY:
        grid = custom_grids.get(algo)

        tuner = HyperparameterTuner(
            algo=algo,
            method=method,
            cv=cv,
            n_iter=n_iter,
            param_grid=grid,
            time_series=time_series,
        )

        best_params, best_score = tuner.tune(X_train, y_train)
        tuner.print_results()

        if save:
            tuner.save_results()

        summary[algo] = {
            "best_params":    best_params,
            "best_cv_score":  round(best_score, 4) if best_score == best_score else None,
        }

    _print_summary_table(summary)
    return summary


def _print_summary_table(summary: dict) -> None:
    rows = [
        {"Model": algo, "Best CV Score": info["best_cv_score"], "Best Params": str(info["best_params"])}
        for algo, info in summary.items()
    ]
    df = pd.DataFrame(rows).sort_values("Best CV Score", ascending=(CFG.evaluation.task != "classification"))
    sep = "=" * 70
    print(f"\n{sep}\nTuning Summary\n{sep}")
    print(df.to_string(index=False))
    print(sep)