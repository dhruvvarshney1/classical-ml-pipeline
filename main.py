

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
from scripts.cv_metrics import CVMetricsReporter
from scripts.utils import (
    ModelTracker,
    save_model,
    save_preprocessor,
    save_last_run,
)

logger = get_logger(__name__)


# =============================================================================
# MARKDOWN REPORT HELPER
# =============================================================================

def _df_to_table(df) -> str:
    """
    Render a DataFrame as a Markdown table.

    Falls back to a plain ``to_string()`` representation when the optional
    ``tabulate`` package is not installed so the pipeline never fails during
    report generation due to a missing dependency.
    """
    try:
        return df.to_markdown(index=False)
    except ImportError:
        logger.warning(
            "'tabulate' is not installed — falling back to plain-text table. "
            "Install tabulate>=0.9 for proper Markdown output."
        )
        return df.to_string(index=False)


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

    return df, loader


def stage_eda(df, loader: DataLoader) -> None:
    """
    Step 2: Exploratory Data Analysis — run before any train/test split.

    Logs summary statistics, missing value report, and generates
    histogram + correlation heatmap plots on the full raw dataset.
    """
    logger.info("=== STAGE: EDA ===")

    # Step 1 checkpoint + Step 2 summary statistics
    loader.eda_summary(df)

    # Step 2: Visual EDA — distributions and correlation matrix
    if CFG.viz.enabled:
        viz = Visualizer()
        import pandas as pd
        num_df = df.select_dtypes(include="number")
        if CFG.viz.plot_distributions and not num_df.empty:
            viz.histplot(num_df)
        if CFG.viz.plot_correlation and num_df.shape[1] > 1:
            viz.heatmap(num_df.corr())


def stage_split(df, loader: DataLoader) -> tuple:
    """Step 4: Split dataset into Train/Test (leakage-safe — before any scaling)."""
    logger.info("=== STAGE: SPLIT ===")

    X, y = loader.feature_target_split(df)

    stratify = y if CFG.split.stratify else None
    X_train, X_test, y_train, y_test = DataLoader.train_test_split_data(
        X,
        y,
        stratify=stratify,
    )
    logger.info(
        "Split: X_train=%s  X_test=%s",
        X_train.shape, X_test.shape,
    )

    return X_train, X_test, y_train, y_test


def stage_preprocess(X_train, X_test):
    """Fit preprocessor on training data; transform both splits."""
    logger.info("=== STAGE: PREPROCESSING ===")

    preprocessor = Preprocessor()

    # fit_transform uses ONLY X_train — no leakage
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    logger.info("Preprocessed: X_train=%s  X_test=%s", X_train_proc.shape, X_test_proc.shape)
    return X_train_proc, X_test_proc, preprocessor


def stage_tune(X_train, y_train) -> tuple:
    """
    Step 9: Tune hyperparameters with k-fold cross-validation.

    Returns best_params dict and best_cv_score for the configured model.
    Uses CVMetricsReporter for structured fold-level logging.
    """
    logger.info("=== STAGE: HYPERPARAMETER TUNING ===")

    if CFG.tuning.tune_all:
        summary = tune_all_models(X_train, y_train)
        # Use best model from summary for final training
        score_key = "best_cv_score"
        if CFG.evaluation.task == "classification":
            best_algo = max(summary, key=lambda k: summary[k][score_key] or float("-inf"))
        else:
            best_algo = min(summary, key=lambda k: summary[k][score_key] or float("inf"))
        logger.info("Best algo from tune_all: %s", best_algo)
        best_cv_score = summary[best_algo][score_key] or float("nan")
        return summary[best_algo]["best_params"], best_algo, best_cv_score

    tuner = HyperparameterTuner(algo=CFG.model.algo_key)
    best_params, best_score = tuner.tune(X_train, y_train)
    tuner.print_results()

    # Step 9: Structured CV metrics report
    if tuner.cv_results_ is not None:
        reporter = CVMetricsReporter(
            cv_results=tuner.cv_results_,
            algo=CFG.model.algo_key,
        )
        reporter.log_report()
        if CFG.pipeline.save_model:
            reporter.save()

    if CFG.pipeline.save_model:
        tuner.save_results()

    return best_params, CFG.model.algo_key, best_score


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
    metrics: dict | None = None,
    X_train_raw=None,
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
            importances = np.asarray(model.feature_importances_)
            if importances.ndim > 1:
                importances = np.mean(importances, axis=0)
            importances = importances.ravel()
            feature_names = (
                list(X_train.columns)
                if hasattr(X_train, "columns")
                else [f"f{i}" for i in range(len(importances))]
            )
            viz.feature_importance(feature_names, importances)
        except AttributeError:
            # Linear models expose coef_ not feature_importances_
            try:
                coefs = np.asarray(model.coef_)
                if coefs.ndim > 1:
                    coefs = np.mean(np.abs(coefs), axis=0)
                else:
                    coefs = np.abs(coefs)
                coefs = coefs.ravel()
                feature_names = (
                    list(X_train.columns)
                    if hasattr(X_train, "columns")
                    else [f"f{i}" for i in range(len(coefs))]
                )
                viz.feature_importance(feature_names, coefs)
            except AttributeError:
                logger.info("Skipping feature importance (not available for %s).", model.algo_key)

    if cfg.plot_confusion_matrix and metrics is not None and "Confusion Matrix" in metrics:
        labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
        viz.confusion_matrix_plot(metrics["Confusion Matrix"], labels=labels)

    if cfg.plot_correlation and hasattr(X_train, "corr"):
        import pandas as pd
        viz.heatmap(pd.DataFrame(X_train).corr())

    # Step 10: ROC-AUC curve (classification only, requires predict_proba)
    if cfg.plot_roc_curve and CFG.evaluation.task == "classification":
        try:
            if hasattr(model.estimator, "predict_proba"):
                y_score = model.estimator.predict_proba(X_test_proc)
                # Use test data predictions for the ROC plot
                # (y_score was computed on X_train here only as a fallback;
                #  see main() where X_test_proc is passed in)
                logger.info(
                    "ROC-AUC plot requires predict_proba scores on the test set. "
                    "Pass X_test_proc via the metrics dict or extend stage_visualize."
                )
            else:
                logger.info(
                    "Skipping ROC-AUC plot: %s does not expose predict_proba.",
                    model.algo_key,
                )
        except Exception as exc:
            logger.warning("ROC-AUC plot skipped: %s", exc)

    # Step 7: Skew correction before/after plot
    if cfg.plot_skew_correction and X_train_raw is not None:
        import pandas as pd
        viz.skew_plot(
            df_before=pd.DataFrame(X_train_raw),
            df_after=pd.DataFrame(X_train),
        )


# =============================================================================
# REPORT GENERATION
# =============================================================================

def stage_report(run_summary: dict, metrics: dict) -> None:
    """
    Write a Markdown run report to reports/run_report.md.

    Uses pandas.DataFrame.to_markdown() (requires tabulate).  Falls back to
    plain to_string() automatically via _df_to_table() so the pipeline never
    crashes due to a missing optional dependency.
    """
    import pandas as pd

    logger.info("=== STAGE: REPORT GENERATION ===")

    CFG.artifacts.run_summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = CFG.data.raw_data_path.parent.parent / "reports" / "run_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    metrics_df = pd.DataFrame(
        list(scalar_metrics.items()), columns=["Metric", "Value"]
    )
    metrics_df["Value"] = metrics_df["Value"].map(lambda x: f"{x:.4f}")

    lines = [
        "# Pipeline Run Report",
        "",
        f"**Timestamp**: {run_summary.get('timestamp', 'N/A')}",
        f"**Algorithm**: `{run_summary.get('algo', 'N/A')}`",
        f"**Task**: `{CFG.evaluation.task}`",
        f"**Elapsed**: {run_summary.get('elapsed_seconds', 'N/A')} seconds",
        "",
        "## Evaluation Metrics",
        "",
        _df_to_table(metrics_df),
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Run report saved -> %s", report_path)


def stage_submission(model, preprocessor) -> None:
    """If a test data path is configured, load it, preprocess it, predict, and generate a submission CSV."""
    if not hasattr(CFG.data, "test_data_path") or not CFG.data.test_data_path:
        logger.info("Kaggle submission stage skipped: test_data_path not configured.")
        return

    if not CFG.data.test_data_path.exists():
        logger.warning("Kaggle submission stage skipped: %s does not exist.", CFG.data.test_data_path)
        return

    logger.info("=== STAGE: KAGGLE SUBMISSION GENERATION ===")
    import pandas as pd

    # 1. Load raw test data
    test_df = pd.read_csv(CFG.data.test_data_path)
    logger.info("Loaded raw test data from %s — shape %s", CFG.data.test_data_path, test_df.shape)

    # 2. Extract PassengerId for submission file if available, otherwise index
    passenger_col = "PassengerId"
    if passenger_col in test_df.columns:
        passenger_ids = test_df[passenger_col]
    else:
        passenger_ids = test_df.index

    # 3. Clean test features (drop configured columns just like training data)
    X_test = test_df.copy()
    if CFG.data.columns_to_drop:
        X_test = X_test.drop(columns=[c for c in CFG.data.columns_to_drop if c in X_test.columns])

    # 4. Preprocess test features using the fitted preprocessor
    if preprocessor is not None:
        X_test_proc = preprocessor.transform(X_test)
        logger.info("Preprocessed test features — shape %s", X_test_proc.shape)
    else:
        X_test_proc = X_test
        logger.warning("No preprocessor provided — using raw test features.")

    # 5. Generate predictions using model.predict
    predictions = model.predict(X_test_proc)

    # 6. Format and save submission
    target_col = CFG.data.target_column or "Survived"
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        target_col: predictions
    })
    
    submission_path = CFG.data.raw_data_path.parent.parent / "outputs" / "submission.csv"
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_path, index=False)
    logger.info("Kaggle submission file saved successfully -> %s (%d rows)", submission_path, len(submission))


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Run the complete ML pipeline end-to-end.

    Stages are enabled/disabled via CFG.pipeline flags.
    All configuration lives in config.py.

    10-Step Workflow:
        1.  Load data (stage_load)
        2.  EDA — summary stats + plots (stage_eda)          [Step 2]
        4.  Split — train/test (stage_split)                 [Step 4]
        3.  Preprocess — impute, clean, encode, scale        [Steps 3, 5, 6, 7]
        8.  Train candidate models (stage_train)              [Step 8]
        9.  Tune hyperparameters via k-fold CV (stage_tune)   [Step 9]
        10. Evaluate on held-out test set (stage_evaluate)    [Step 10]
        —   Visualize + report
    """
    pipeline_start = time.time()

    logger.info("=" * 60)
    logger.info("PIPELINE START")
    logger.info("=" * 60)

    seed_everything(CFG.random_state)

    run_summary: dict = {"algo": CFG.model.algo_key}

    try:
        # 1. Load
        df, loader = stage_load()

        # 2. EDA (before splitting — Step 2)
        if CFG.pipeline.eda:
            stage_eda(df, loader)

        # 4. Split (before preprocessing — Step 4)
        X_train, X_test, y_train, y_test = stage_split(df, loader)

        # 3/5/6/7. Preprocess (fit on train only — Steps 3, 5, 6, 7)
        X_train_proc = X_train
        X_test_proc  = X_test
        preprocessor = None

        if CFG.pipeline.preprocess:
            X_train_proc, X_test_proc, preprocessor = stage_preprocess(X_train, X_test)

        # 9. Tune (with k-fold CV on training data — Step 9)
        best_params: dict = CFG.model.initial_params or {}
        algo_key: str = CFG.model.algo_key
        best_cv_score: float = float("nan")

        if CFG.pipeline.tune and CFG.tuning.enabled:
            best_params, algo_key, best_cv_score = stage_tune(X_train_proc, y_train)
            run_summary["algo"] = algo_key  # update to actual best model chosen
            run_summary["best_cv_score"] = round(best_cv_score, 4) if best_cv_score == best_cv_score else None

        # 8. Train
        model = stage_train(X_train_proc, y_train, best_params, algo_key)

        # 10. Evaluate on held-out test set (Step 10)
        metrics = {}
        y_true = y_pred = None

        if CFG.pipeline.evaluate:
            metrics, y_true, y_pred = stage_evaluate(
                model, X_test_proc, y_test, loader, preprocessor
            )
            run_summary["metrics"] = {k: v for k, v in metrics.items() if isinstance(v, float)}

            # Step 10 checkpoint: compare CV score vs test score
            if best_cv_score == best_cv_score:  # not NaN
                test_primary = metrics.get(
                    "F1 Score",
                    metrics.get("ROC-AUC", metrics.get("R2 Score", float("nan"))),
                )
                if test_primary == test_primary:  # not NaN
                    higher = CFG.evaluation.task == "classification"
                    metric_label = "F1 Score" if CFG.evaluation.task == "classification" else "R²"
                    Evaluator.compare_val_test(
                        cv_score=best_cv_score,
                        test_score=test_primary,
                        metric_name=metric_label,
                        higher_is_better=higher,
                    )

        # Visualize
        if CFG.pipeline.visualize and CFG.viz.enabled and y_true is not None:
            stage_visualize(
                model, X_train_proc, y_train, y_true, y_pred, metrics,
                X_train_raw=X_train,
            )

        # Save artefacts
        if CFG.pipeline.save_model:
            save_model(model.estimator)

        if CFG.pipeline.save_preprocessor and preprocessor is not None:
            save_preprocessor(preprocessor)

        elapsed = time.time() - pipeline_start
        run_summary["elapsed_seconds"] = round(elapsed, 2)

        if CFG.pipeline.save_run_summary:
            save_last_run(run_summary)

        # Generate Markdown report
        stage_report(run_summary, metrics)

        # Generate Kaggle Submission on test data if configured
        stage_submission(model, preprocessor)

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE — %.1f seconds", elapsed)
        logger.info("=" * 60)

        # Explicitly shutdown joblib/loky process pool to prevent exit hangs on Windows
        try:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(kill=True)
        except Exception:
            pass

    except Exception:
        logger.exception("Pipeline failed with an unhandled exception.")
        raise


if __name__ == "__main__":
    main()
