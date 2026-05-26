"""
main.py — Pipeline orchestration entry point.

Run the full ML pipeline with:
    python main.py

Every stage is controlled exclusively by config.py.
No values are hardcoded here.
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np

from config import CFG
from logger import get_logger
from scripts.loader import DataLoader
from scripts.preprocessing import Preprocessor
from scripts.model import Model
from scripts.tune import HyperparameterTuner, tune_all_models
from scripts.eval import Evaluator
from scripts.visualize import Visualizer
from scripts.utils import (
    ModelTracker,
    save_model,
    save_preprocessor,
    save_last_run,
)

logger = get_logger(__name__)


# =============================================================================
# REPRODUCIBILITY (Issue 16 fix)
# =============================================================================

def seed_everything(seed: int) -> None:
    """
    Seed all RNG sources for deterministic runs.

    Parameters
    ----------
    seed : int
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global seed set to %d.", seed)


# =============================================================================
# PIPELINE STAGES
# =============================================================================

def stage_load() -> tuple:
    """Load raw data, drop unwanted columns, and split features / target."""
    logger.info("=== STAGE: DATA LOADING ===")

    loader = DataLoader()
    df = loader.load_data(CFG.data.raw_data_path)

    # Drop configured columns
    if CFG.data.columns_to_drop:
        df = df.drop(columns=[c for c in CFG.data.columns_to_drop if c in df.columns])
        logger.info("Dropped columns: %s", CFG.data.columns_to_drop)

    X, y = loader.feature_target_split(df)

    X_train, X_test, y_train, y_test = DataLoader.train_test_split_data(X, y)
    logger.info(
        "Split: X_train=%s  X_test=%s",
        X_train.shape, X_test.shape,
    )

    return X_train, X_test, y_train, y_test, loader


def stage_preprocess(X_train, X_test):
    """Fit preprocessor on training data; transform both splits."""
    logger.info("=== STAGE: PREPROCESSING ===")

    preprocessor = Preprocessor()

    # fit_transform uses ONLY X_train — no leakage
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    logger.info("Preprocessed: X_train=%s  X_test=%s", X_train_proc.shape, X_test_proc.shape)
    return X_train_proc, X_test_proc, preprocessor


def stage_tune(X_train, y_train) -> dict:
    """
    Optionally tune hyperparameters.

    Returns best_params dict for the configured model.
    """
    logger.info("=== STAGE: HYPERPARAMETER TUNING ===")

    if CFG.tuning.tune_all:
        summary = tune_all_models(X_train, y_train)
        # Use best model from summary for final training
        best_algo = min(
            summary, key=lambda k: summary[k]["best_cv_rmse"] or float("inf")
        )
        logger.info("Best algo from tune_all: %s", best_algo)
        return summary[best_algo]["best_params"], best_algo

    tuner = HyperparameterTuner(algo=CFG.model.algo_key)
    best_params, best_rmse = tuner.tune(X_train, y_train)
    tuner.print_results()

    if CFG.pipeline.save_model:
        tuner.save_results()

    return best_params, CFG.model.algo_key


def stage_train(X_train, y_train, best_params: dict, algo_key: str) -> Model:
    """Train the final model with the best hyperparameters."""
    logger.info("=== STAGE: TRAINING ===")

    model = Model(
        name=algo_key,
        algo_key=algo_key,
        initial_params=best_params,
    )
    model.fit(X_train, y_train)
    return model


def stage_evaluate(
    model: Model,
    X_test,
    y_test,
    loader: DataLoader,
    preprocessor: Preprocessor,
) -> dict:
    """Generate predictions and compute evaluation metrics."""
    logger.info("=== STAGE: EVALUATION ===")

    y_pred_raw = model.predict(X_test)

    # Bug 4 fix: inverse-transform predictions if log was applied to target
    y_pred = loader.inverse_transform_target(y_pred_raw)
    y_true = loader.inverse_transform_target(np.asarray(y_test))

    n_features = X_test.shape[1] if hasattr(X_test, "shape") else None

    if CFG.evaluation.task == "regression":
        metrics = Evaluator.eval_reg(y_true, y_pred, n_features=n_features)
    else:
        metrics = Evaluator.eval_class(y_true, y_pred)

    ModelTracker.record_performance(
        model_name=model.algo_key,
        metrics={k: v for k, v in metrics.items() if isinstance(v, float)},
        params=model.get_params(),
    )

    return metrics, y_true, y_pred


def stage_visualize(
    model: Model,
    X_train,
    y_train,
    y_true,
    y_pred,
) -> None:
    """Generate and save all configured diagnostic plots."""
    logger.info("=== STAGE: VISUALIZATION ===")

    viz = Visualizer()
    cfg = CFG.viz

    if cfg.plot_distributions:
        import pandas as pd
        if hasattr(X_train, "columns"):
            viz.histplot(pd.DataFrame(X_train))

    if cfg.plot_residuals:
        viz.residual_plot(y_true, y_pred)

    if cfg.plot_actual_vs_pred:
        viz.actual_vs_predicted(y_true, y_pred)

    if cfg.plot_feature_imp:
        try:
            importances = model.feature_importances_
            feature_names = (
                list(X_train.columns)
                if hasattr(X_train, "columns")
                else [f"f{i}" for i in range(len(importances))]
            )
            viz.feature_importance(feature_names, importances)
        except AttributeError:
            # Linear models expose coef_ not feature_importances_
            try:
                coefs = np.abs(model.coef_)
                feature_names = (
                    list(X_train.columns)
                    if hasattr(X_train, "columns")
                    else [f"f{i}" for i in range(len(coefs))]
                )
                viz.feature_importance(feature_names, coefs)
            except AttributeError:
                logger.info("Skipping feature importance (not available for %s).", model.algo_key)

    if cfg.plot_correlation and hasattr(X_train, "corr"):
        import pandas as pd
        viz.heatmap(pd.DataFrame(X_train).corr())


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Run the complete ML pipeline end-to-end.

    Stages are enabled/disabled via CFG.pipeline flags.
    All configuration lives in config.py.
    """
    pipeline_start = time.time()

    logger.info("=" * 60)
    logger.info("PIPELINE START")
    logger.info("=" * 60)

    seed_everything(CFG.random_state)

    run_summary: dict = {"algo": CFG.model.algo_key}

    try:
        # 1. Load
        X_train, X_test, y_train, y_test, loader = stage_load()

        # 2. Preprocess
        X_train_proc = X_train
        X_test_proc  = X_test
        preprocessor = None

        if CFG.pipeline.preprocess:
            X_train_proc, X_test_proc, preprocessor = stage_preprocess(X_train, X_test)

        # 3. Tune
        best_params: dict = CFG.model.initial_params or {}
        algo_key: str = CFG.model.algo_key

        if CFG.pipeline.tune and CFG.tuning.enabled:
            best_params, algo_key = stage_tune(X_train_proc, y_train)

        # 4. Train
        model = stage_train(X_train_proc, y_train, best_params, algo_key)

        # 5. Evaluate
        metrics = {}
        y_true = y_pred = None

        if CFG.pipeline.evaluate:
            metrics, y_true, y_pred = stage_evaluate(
                model, X_test_proc, y_test, loader, preprocessor
            )
            run_summary["metrics"] = {k: v for k, v in metrics.items() if isinstance(v, float)}

        # 6. Visualize
        if CFG.pipeline.visualize and CFG.viz.enabled and y_true is not None:
            stage_visualize(model, X_train_proc, y_train, y_true, y_pred)

        # 7. Save artefacts
        if CFG.pipeline.save_model:
            save_model(model.estimator)

        if CFG.pipeline.save_preprocessor and preprocessor is not None:
            save_preprocessor(preprocessor)

        elapsed = time.time() - pipeline_start
        run_summary["elapsed_seconds"] = round(elapsed, 2)

        if CFG.pipeline.save_run_summary:
            save_last_run(run_summary)

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE — %.1f seconds", elapsed)
        logger.info("=" * 60)

    except Exception:
        logger.exception("Pipeline failed with an unhandled exception.")
        raise


if __name__ == "__main__":
    main()
