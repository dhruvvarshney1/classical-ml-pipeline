"""
utils.py — Model tracking, persistence, and run-summary utilities.

Changes vs original:
  - All imports from config now use CFG (fixes Issue 5 — config.py was missing).
  - ModelTracker.clear_history: removed input() blocking call (Issue 15).
    Pass confirm=False to delete without prompt in automated pipelines.
  - save_model / load_model / save_preprocessor / load_preprocessor:
    paths default to CFG.artifacts rather than hardcoded strings.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class ModelTracker:
    """
    Track and log model performance metrics with timestamps.

    All records are appended to a CSV specified in config so every experiment
    run is preserved and comparable.
    """

    @staticmethod
    def _perf_path() -> Path:
        return CFG.artifacts.performance_log_path

    @staticmethod
    def _ensure_log_dir() -> None:
        CFG.artifacts.performance_log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def record_performance(
        model_name: str,
        metrics: Dict[str, float],
        params: Optional[Dict[str, Any]] = None,
        notes: str = "",
    ) -> None:
        """
        Append a performance record for one model run.

        Parameters
        ----------
        model_name : str
        metrics : dict of metric_name → value
        params : dict of hyperparameter_name → value, optional
        notes : str, optional
        """
        ModelTracker._ensure_log_dir()

        record: dict[str, Any] = {
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": model_name,
            **metrics,
        }

        if params:
            for key, val in params.items():
                record[f"param_{key}"] = val

        if notes:
            record["notes"] = notes

        df_record = pd.DataFrame([record])
        path = ModelTracker._perf_path()

        if path.exists():
            df_combined = pd.concat(
                [pd.read_csv(path), df_record], ignore_index=True
            )
        else:
            df_combined = df_record

        df_combined.to_csv(path, index=False)

        logger.info("Recorded %s | metrics=%s | params=%s", model_name, metrics, params)

    @staticmethod
    def get_performance_history(model_name: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve performance history, optionally filtered to one model.

        Returns
        -------
        pd.DataFrame — sorted newest first
        """
        path = ModelTracker._perf_path()

        if not path.exists():
            logger.info("No performance history found.")
            return pd.DataFrame()

        df = pd.read_csv(path)

        if model_name:
            df = df[df["model_name"] == model_name]

        return df.sort_values("timestamp", ascending=False).reset_index(drop=True)

    @staticmethod
    def get_best_model(
        metric: str = "R2 Score",
        higher_is_better: bool = True,
    ) -> Dict[str, Any]:
        """
        Return the record of the best-performing model for a given metric.

        Parameters
        ----------
        metric : str — column name to compare
        higher_is_better : bool

        Returns
        -------
        dict
        """
        df = ModelTracker.get_performance_history()

        if df.empty:
            logger.warning("No performance history found.")
            return {}

        if metric not in df.columns:
            logger.warning("Metric '%s' not found in records.", metric)
            return {}

        best_idx    = df[metric].idxmax() if higher_is_better else df[metric].idxmin()
        best_record = df.loc[best_idx].to_dict()

        logger.info(
            "Best Model: %s | %s=%.4f | ts=%s",
            best_record["model_name"], metric,
            best_record[metric], best_record["timestamp"],
        )
        return best_record

    @staticmethod
    def print_summary() -> None:
        """Print all recorded performance records."""
        df = ModelTracker.get_performance_history()
        if df.empty:
            logger.info("No performance history found.")
            return
        sep = "=" * 80
        print(f"\n{sep}\nMODEL PERFORMANCE HISTORY\n{sep}")
        print(df.to_string(index=False))
        print(sep + "\n")

    @staticmethod
    def clear_history(confirm: bool = True) -> None:
        """
        Delete the performance history CSV.

        Parameters
        ----------
        confirm : bool
            If True (default), a ValueError is raised to prevent accidental
            deletion.  Pass confirm=False explicitly to allow deletion in
            automated pipelines.

        Issue 15 fix: removed input() blocking call which hung non-interactive runs.
        """
        path = ModelTracker._perf_path()

        if not path.exists():
            logger.info("No performance history to clear.")
            return

        if confirm:
            raise ValueError(
                "Pass confirm=False to ModelTracker.clear_history() to confirm deletion."
            )

        path.unlink()
        logger.info("Performance history cleared.")


# =============================================================================
# MODEL / PREPROCESSOR PERSISTENCE
# =============================================================================

def _joblib():
    """Lazy import joblib with a helpful error if missing."""
    try:
        import joblib
        return joblib
    except ImportError:
        raise ImportError("joblib is required.  Install with: pip install joblib")


def save_model(model, filepath: str | Path | None = None) -> None:
    """
    Serialize a trained model to disk with joblib.

    Parameters
    ----------
    model : fitted estimator
    filepath : path to write.  Defaults to CFG.artifacts.model_path.
    """
    path = Path(filepath) if filepath else CFG.artifacts.model_path
    path.parent.mkdir(parents=True, exist_ok=True)
    _joblib().dump(model, path)
    logger.info("Model saved -> %s", path)


def load_model(filepath: str | Path | None = None):
    """
    Load a serialized model from disk.

    Parameters
    ----------
    filepath : path to read.  Defaults to CFG.artifacts.model_path.

    Returns
    -------
    fitted estimator
    """
    path = Path(filepath) if filepath else CFG.artifacts.model_path

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = _joblib().load(path)
    logger.info("Model loaded <- %s", path)
    return model


def save_preprocessor(preprocessor, filepath: str | Path | None = None) -> None:
    """
    Serialize a fitted preprocessor to disk.

    Parameters
    ----------
    preprocessor : fitted Preprocessor instance
    filepath : path to write.  Defaults to CFG.artifacts.preprocessor_path.
    """
    path = Path(filepath) if filepath else CFG.artifacts.preprocessor_path
    path.parent.mkdir(parents=True, exist_ok=True)
    _joblib().dump(preprocessor, path)
    logger.info("Preprocessor saved -> %s", path)


def load_preprocessor(filepath: str | Path | None = None):
    """
    Load a fitted preprocessor from disk.

    Parameters
    ----------
    filepath : path to read.  Defaults to CFG.artifacts.preprocessor_path.

    Returns
    -------
    fitted Preprocessor instance
    """
    path = Path(filepath) if filepath else CFG.artifacts.preprocessor_path

    if not path.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {path}")

    preprocessor = _joblib().load(path)
    logger.info("Preprocessor loaded <- %s", path)
    return preprocessor


def save_last_run(summary: Dict[str, Any], filepath: str | Path | None = None) -> None:
    """
    Write the most recent pipeline run summary to a JSON file.

    Parameters
    ----------
    summary : dict — run metadata and metrics
    filepath : path.  Defaults to CFG.artifacts.run_summary_path.
    """
    path = Path(filepath) if filepath else CFG.artifacts.run_summary_path
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **summary,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    logger.info("Run summary saved -> %s", path)
