"""
cv_metrics.py — Step 9: Structured Cross-Validation Metrics Reporting

Provides ``CVMetricsReporter`` which takes a ``cv_results_`` DataFrame from
any scikit-learn search object and produces per-fold score breakdowns,
mean ± std summaries, and optional CSV export.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class CVMetricsReporter:
    """
    Structured reporting of cross-validation results from a hyperparameter search.

    Parameters
    ----------
    cv_results : pd.DataFrame
        The ``cv_results_`` attribute of a fitted GridSearchCV or
        RandomizedSearchCV object.
    algo : str
        Algorithm name (for display/logging).
    task : str
        ``"classification"`` or ``"regression"`` (controls score sign).
    """

    def __init__(
        self,
        cv_results: pd.DataFrame,
        algo: str = "model",
        task: str | None = None,
    ) -> None:
        self.cv_results = cv_results.copy()
        self.algo       = algo
        self.task       = task or CFG.evaluation.task

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def summary(self, top_n: int = 10) -> pd.DataFrame:
        """
        Return a tidy summary DataFrame of the top-N CV configurations.

        Columns: parameter columns, CV_SCORE (mean), CV_STD, RANK.

        Parameters
        ----------
        top_n : int

        Returns
        -------
        pd.DataFrame
        """
        param_cols = [c for c in self.cv_results.columns if c.startswith("param_")]
        keep = param_cols + ["mean_test_score", "std_test_score", "rank_test_score"]

        df = (
            self.cv_results[keep]
            .copy()
            .sort_values("rank_test_score")
            .head(top_n)
            .reset_index(drop=True)
        )

        # For regression the scorer returns negative values (neg_rmse) — flip back
        if self.task != "classification":
            df["mean_test_score"] = -df["mean_test_score"]

        df = df.rename(columns={
            "mean_test_score":  "CV_SCORE",
            "std_test_score":   "CV_STD",
            "rank_test_score":  "RANK",
        })

        return df

    def fold_scores(self) -> pd.DataFrame:
        """
        Return a DataFrame with individual split (fold) scores for the
        best configuration (rank == 1).

        Returns
        -------
        pd.DataFrame — columns: [fold, score]
        """
        best_row = self.cv_results[self.cv_results["rank_test_score"] == 1].iloc[0]
        split_cols = sorted([c for c in self.cv_results.columns if c.startswith("split") and c.endswith("_test_score")])

        scores = best_row[split_cols].values.astype(float)
        if self.task != "classification":
            scores = -scores  # un-negate

        return pd.DataFrame({
            "fold":  [f"Fold {i + 1}" for i in range(len(scores))],
            "score": scores,
        })

    def log_report(self, top_n: int = 10) -> None:
        """
        Log a formatted CV report including the fold-level score breakdown.

        Parameters
        ----------
        top_n : int — number of top configurations to display
        """
        sep = "=" * 60

        # --- Top-N configurations ---
        summary_df = self.summary(top_n=top_n)
        logger.info(sep)
        logger.info("CV METRICS REPORT — %s", self.algo.upper())
        logger.info(sep)
        logger.info("Top-%d configurations:\n%s", top_n, summary_df.to_string(index=False))

        # --- Best config fold breakdown ---
        try:
            fold_df = self.fold_scores()
            mean_score = fold_df["score"].mean()
            std_score  = fold_df["score"].std()
            logger.info(
                "\nBest config — per-fold scores:\n%s",
                fold_df.to_string(index=False),
            )
            logger.info("Mean: %.4f  ±  Std: %.4f", mean_score, std_score)
        except Exception as exc:
            logger.warning("Could not extract fold scores: %s", exc)

        logger.info(sep)

    def save(self, path: str | Path | None = None) -> str:
        """
        Append the full CV summary to a CSV file.

        Parameters
        ----------
        path : str | Path, optional
            Defaults to ``CFG.artifacts.tuning_log_path``.

        Returns
        -------
        str — resolved file path
        """
        path = Path(path) if path else CFG.artifacts.tuning_log_path
        path.parent.mkdir(parents=True, exist_ok=True)

        summary_df = self.summary(top_n=len(self.cv_results))
        summary_df.insert(0, "algo", self.algo)

        if path.exists():
            existing = pd.read_csv(path)
            combined = pd.concat([existing, summary_df], ignore_index=True)
        else:
            combined = summary_df

        combined.to_csv(path, index=False)
        logger.info("CV metrics saved -> %s", path)
        return str(path)
