"""
eval.py — Model evaluation for regression and classification.

Changes vs original (Issue 13):
  - Added explained_variance_score to eval_reg.
  - All print output replaced with structured logger calls.
  - eval_reg accepts n_features from config by default.
"""

from __future__ import annotations

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """
    Stateless evaluation utilities for regression and classification.

    All methods are static; no instance state is required.
    """

    # =========================================================================
    # REGRESSION
    # =========================================================================

    @staticmethod
    def safe_mape(y_true, y_pred, epsilon: float = 1e-6) -> float:
        """
        Mean Absolute Percentage Error with epsilon guard against division by zero.

        Parameters
        ----------
        y_true, y_pred : array-like
        epsilon : float — added to denominator to avoid zero-division

        Returns
        -------
        float
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return float(
            np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon)))
        )

    @staticmethod
    def adjusted_r2(r2: float, n_samples: int, n_features: int | None) -> float | None:
        """
        Adjusted R² — penalises for the number of predictors.

        Returns None when n_features is unknown or the formula is undefined
        (n_samples ≤ n_features + 1).
        """
        if n_features is None:
            return None
        if n_samples <= n_features + 1:
            return None
        return 1 - ((1 - r2) * (n_samples - 1)) / (n_samples - n_features - 1)

    @staticmethod
    def eval_reg(
        y_true,
        y_pred,
        n_features: int | None = None,
    ) -> dict[str, float]:
        """
        Compute and log regression metrics.

        Parameters
        ----------
        y_true, y_pred : array-like — must be in the ORIGINAL scale.
                         Inverse-transform log-predictions before calling this.
        n_features : int, optional — number of input features for Adjusted R².

        Returns
        -------
        dict of metric_name → value
        """
        cfg = CFG.evaluation

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        metrics: dict[str, float] = {}

        if cfg.compute_mae:
            metrics["MAE"]  = float(mean_absolute_error(y_true, y_pred))

        if cfg.compute_mse:
            metrics["MSE"]  = float(mean_squared_error(y_true, y_pred))

        if cfg.compute_rmse:
            metrics["RMSE"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        if cfg.compute_mape:
            metrics["MAPE"] = Evaluator.safe_mape(y_true, y_pred)

        if cfg.compute_r2:
            r2 = float(r2_score(y_true, y_pred))
            metrics["R2 Score"] = r2

            if cfg.compute_adj_r2:
                adj_r2 = Evaluator.adjusted_r2(r2, len(y_true), n_features)
                if adj_r2 is not None:
                    metrics["Adjusted R2"] = adj_r2

        if cfg.compute_ev:
            metrics["Explained Variance"] = float(
                explained_variance_score(y_true, y_pred)
            )

        logger.info("Regression Metrics")
        logger.info("-" * 30)
        for key, val in metrics.items():
            logger.info("%-20s: %.4f", key, val)

        return metrics

    # =========================================================================
    # CLASSIFICATION
    # =========================================================================

    @staticmethod
    def eval_class(
        y_true,
        y_pred,
    ) -> dict:
        """
        Compute and log classification metrics.

        Parameters
        ----------
        y_true, y_pred : array-like of class labels

        Returns
        -------
        dict containing scalar metrics, confusion matrix, and classification report
        """
        cfg = CFG.evaluation

        metrics: dict = {}

        if cfg.compute_accuracy:
            metrics["Accuracy"]  = float(accuracy_score(y_true, y_pred))

        if cfg.compute_precision:
            metrics["Precision"] = float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            )

        if cfg.compute_recall:
            metrics["Recall"] = float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            )

        if cfg.compute_f1:
            metrics["F1 Score"] = float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            )

        # Step 10: ROC-AUC
        if cfg.compute_roc_auc:
            try:
                classes = np.unique(np.concatenate([y_true, y_pred]))
                if len(classes) == 2:
                    # Binary: standard ROC-AUC
                    metrics["ROC-AUC"] = float(
                        roc_auc_score(y_true, y_pred)
                    )
                else:
                    # Multi-class: One-vs-Rest with label binarisation
                    from sklearn.preprocessing import label_binarize
                    y_true_bin = label_binarize(y_true, classes=classes)
                    y_pred_bin = label_binarize(y_pred, classes=classes)
                    metrics["ROC-AUC (OvR)"] = float(
                        roc_auc_score(
                            y_true_bin, y_pred_bin,
                            average="weighted",
                            multi_class="ovr",
                        )
                    )
            except Exception as exc:
                logger.warning("ROC-AUC computation failed: %s", exc)

        cm     = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, zero_division=0)

        logger.info("Classification Metrics")
        logger.info("-" * 30)
        for key, val in metrics.items():
            logger.info("%-15s: %.4f", key, val)
        logger.info("Confusion Matrix\n%s", cm)
        logger.info("Classification Report\n%s", report)

        return {
            **metrics,
            "Confusion Matrix": cm,
            "Classification Report": report,
        }

    # =========================================================================
    # CROSS-VALIDATION vs TEST COMPARISON
    # =========================================================================

    @staticmethod
    def compare_val_test(
        cv_score: float,
        test_score: float,
        metric_name: str = "score",
        higher_is_better: bool = True,
    ) -> None:
        """
        Log a side-by-side comparison of CV score vs held-out test score.

        Issues a WARNING when the performance drop exceeds the configured
        ``val_test_drop_threshold`` — a signal of overfitting or data leakage
        that should trigger a return to Phase 2.

        Parameters
        ----------
        cv_score : float       — best CV score from hyperparameter search
        test_score : float     — metric computed on the held-out test set
        metric_name : str      — human-readable metric label for logging
        higher_is_better : bool — True for accuracy/F1/AUC, False for RMSE/MAE
        """
        threshold = CFG.evaluation.val_test_drop_threshold

        sep = "-" * 50
        logger.info(sep)
        logger.info("STEP 10 — CV vs Test Comparison")
        logger.info(sep)
        logger.info("Metric          : %s", metric_name)
        logger.info("Best CV score   : %.4f", cv_score)
        logger.info("Test set score  : %.4f", test_score)

        if higher_is_better:
            delta = cv_score - test_score
            drop_pct = (delta / (abs(cv_score) + 1e-9)) * 100
        else:
            delta = test_score - cv_score
            drop_pct = (delta / (abs(cv_score) + 1e-9)) * 100

        logger.info("Delta           : %+.4f  (%+.1f%%)", -delta if higher_is_better else delta, -drop_pct if higher_is_better else drop_pct)

        if drop_pct > threshold * 100:
            logger.warning(
                "[WARNING] Test performance dropped %.1f%% vs CV (threshold=%.0f%%). "
                "Possible overfitting or data leakage — consider returning to Phase 2.",
                drop_pct, threshold * 100,
            )
        else:
            logger.info("[OK] Test performance within acceptable range (drop < %.0f%%).", threshold * 100)

        logger.info(sep)
