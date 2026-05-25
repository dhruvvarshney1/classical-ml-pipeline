

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
import numpy as np

from scripts.loader import DataLoader
from scripts.preprocessing import Preprocessor
from scripts.model import RegressionModel
from scripts.eval import Evaluator
from scripts.visualize import Visualizer

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Task → model algo mapping ────────────────────────────────────────────────
TASK_MODELS: dict[str, list[tuple[str, dict]]] = {
    "regression": [
        ("linear", {}),
        ("ridge",  {"alpha": 1.0}),
        ("lasso",  {"alpha": 0.1}),
    ],
    "classification": [
        # Extend scripts/model.py MODEL_LIST to add classifiers, then list them here
        # ("logistic", {"max_iter": 1000}),
        # ("random_forest_clf", {"n_estimators": 100}),
    ],
}


# ── Pipeline ─────────────────────────────────────────────────────────────────

class MLPipeline:
    """
    Configurable end-to-end ML pipeline for any tabular dataset.

    Parameters
    ----------
    data_path : str
        Path to dataset (CSV / XLSX / JSON / Parquet).
    target : str
        Name of the target column.
    task : str
        "regression" or "classification".
    test_size : float
        Fraction of data held out for evaluation (default 0.2).
    impute_strategy : str
        Missing-value strategy passed to Preprocessor (default "median").
    outlier_method : str
        Outlier handling strategy ("cap" | "remove") (default "cap").
    scaling_method : str
        Feature scaling method ("standard" | "minmax" | "robust") (default "standard").
    tune : bool
        Run Stage 3b hyperparameter tuning after initial training (default False).
    tune_method : str
        Search strategy ("grid" | "random" | "bayesian") (default "grid").
    tune_cv : int
        CV folds for tuning (default 5).
    custom_models : list[tuple[str, dict]] | None
        Override default model list, e.g. [("ridge", {"alpha": 5})].
    save_artifacts : bool
        Persist trained models & preprocessor to models/ directory (default False).
    random_state : int
        Global random seed (default 42).
    """

    def __init__(
        self,
        data_path: str,
        target: str,
        task: Literal["regression", "classification"] = "regression",
        test_size: float = 0.2,
        impute_strategy: str = "median",
        outlier_method: str = "cap",
        scaling_method: str = "standard",
        tune: bool = False,
        tune_method: str = "grid",
        tune_cv: int = 5,
        custom_models: list[tuple[str, dict]] | None = None,
        save_artifacts: bool = False,
        random_state: int = 42,
    ) -> None:
        if task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got '{task}'")

        self.data_path       = data_path
        self.target          = target
        self.task            = task
        self.test_size       = test_size
        self.impute_strategy = impute_strategy
        self.outlier_method  = outlier_method
        self.scaling_method  = scaling_method
        self.tune            = tune
        self.tune_method     = tune_method
        self.tune_cv         = tune_cv
        self.custom_models   = custom_models or TASK_MODELS[task]
        self.save_artifacts  = save_artifacts
        self.random_state    = random_state

        # State populated during pipeline stages
        self.df: pd.DataFrame | None = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.models:  dict = {}
        self.results: dict = {}

        logger.info(
            "Pipeline configured | task=%s | target='%s' | test_size=%.0f%% | tune=%s",
            task, target, test_size * 100, tune,
        )

    # ── Stage 1: Load & Explore ──────────────────────────────────────────────

    def load_and_explore(self) -> None:
        logger.info("── STAGE 1 | Load & Explore ─────────────────────────────")

        self.df = DataLoader.load_data(self.data_path)
        rows, cols = self.df.shape
        logger.info("✓ Dataset loaded: %d rows × %d columns", rows, cols)

        # Target validation
        if self.target not in self.df.columns:
            raise ValueError(
                f"Target column '{self.target}' not found. "
                f"Available columns: {list(self.df.columns)}"
            )

        logger.info("── Dataset overview ─")
        Preprocessor().dataframe_info(self.df)

        logger.info("── Descriptive statistics ─")
        print(self.df.describe(include="all").T.to_string())

        missing = self.df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            logger.info("── Missing values ─\n%s", missing.to_string())
        else:
            logger.info("✓ No missing values detected")

    # ── Stage 2: Preprocess ──────────────────────────────────────────────────

    def preprocess(self) -> None:
        logger.info("── STAGE 2 | Preprocessing ──────────────────────────────")

        df = self.df.copy()
        preprocessor = Preprocessor()

        # Imputation
        if df.isnull().sum().sum() > 0:
            logger.info("├─ Imputing missing values  strategy=%s", self.impute_strategy)
            df = preprocessor.fill_missing(df, strategy=self.impute_strategy)
        else:
            logger.info("├─ Skipping imputation (no nulls)")

        # Outlier handling (regression only; skip for classification by default)
        if self.task == "regression":
            logger.info("├─ Handling outliers  method=%s", self.outlier_method)
            df = preprocessor.handle_outliers(df, method=self.outlier_method)

        # Feature / target split
        X, y = DataLoader.feature_target_split(df, target=self.target)
        logger.info("├─ Features: %d  |  Samples: %d", X.shape[1], len(y))

        # Train / test split
        logger.info(
            "├─ Train/test split  train=%.0f%%  test=%.0f%%",
            (1 - self.test_size) * 100, self.test_size * 100,
        )
        self.X_train, self.X_test, self.y_train, self.y_test = (
            DataLoader.train_test_split_data(
                X, y, test_size=self.test_size, random_state=self.random_state
            )
        )
        logger.info("├─ Train: %d  |  Test: %d", len(self.y_train), len(self.y_test))

        # Categorical encoding
        cat_cols = self.X_train.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            logger.info("├─ Encoding %d categorical column(s): %s", len(cat_cols), list(cat_cols))
            self.X_train = preprocessor.encode_categorical(self.X_train, drop_first=True)
            self.X_test  = preprocessor.encode_categorical(self.X_test,  drop_first=True)
        else:
            logger.info("├─ No categorical features to encode")

        # Feature scaling
        logger.info("├─ Scaling features  method=%s", self.scaling_method)
        self.X_train = preprocessor.scale_features(self.X_train, method=self.scaling_method)
        self.X_test  = preprocessor.scale_features(self.X_test,  method=self.scaling_method)

        # Persist preprocessor if requested
        if self.save_artifacts:
            from scripts.utils import save_preprocessor
            Path("models").mkdir(exist_ok=True)
            save_preprocessor(preprocessor, "models/preprocessor.pkl")
            logger.info("├─ Preprocessor saved → models/preprocessor.pkl")

        logger.info("✓ Preprocessing complete")

    # ── Stage 3: Train ───────────────────────────────────────────────────────

    def train_models(self) -> None:
        logger.info("── STAGE 3 | Model Training ─────────────────────────────")

        if not self.custom_models:
            raise ValueError(
                f"No models defined for task='{self.task}'. "
                "Pass custom_models or extend TASK_MODELS in main.py."
            )

        for algo_name, params in self.custom_models:
            logger.info("├─ Training %-12s  params=%s", algo_name.upper(), params or "{}")
            model = RegressionModel(algo=algo_name, **params)
            model.fit(self.X_train, self.y_train)
            self.models[algo_name] = model

        logger.info("✓ %d model(s) trained", len(self.models))

    # ── Stage 3b: Tune ───────────────────────────────────────────────────────

    def tune_models(self) -> dict:
        logger.info("── STAGE 3b | Hyperparameter Tuning ─────────────────────")
        logger.info("   method=%-8s  cv=%d", self.tune_method, self.tune_cv)

        from scripts.tune import tune_all_models
        tuning_summary = tune_all_models(
            self.X_train, self.y_train,
            method=self.tune_method,
            cv=self.tune_cv,
            save=True,
        )

        # Re-fit every model with its best hyperparameters
        for algo, info in tuning_summary.items():
            best_params = info["best_params"]
            model = RegressionModel(algo=algo, **best_params)
            model.fit(self.X_train, self.y_train)
            self.models[algo] = model
            logger.info("   ✓ %-12s re-fitted  best_params=%s", algo.upper(), best_params)

        logger.info("✓ Tuning complete")
        return tuning_summary

    # ── Stage 4: Evaluate ────────────────────────────────────────────────────

    def evaluate_models(self) -> None:
        logger.info("── STAGE 4 | Evaluation ─────────────────────────────────")

        eval_fn = (
            Evaluator.eval_reg
            if self.task == "regression"
            else Evaluator.eval_class
        )
        primary_metric = "R2 Score" if self.task == "regression" else "F1"

        for model_name, model in self.models.items():
            y_pred = model.predict(self.X_test)
            metrics = eval_fn(self.y_test, y_pred)
            self.results[model_name] = metrics
            logger.info("── %s ──", model_name.upper())
            for k, v in metrics.items():
                logger.info("   %-20s %.4f", k, v)

        # Comparison table
        logger.info("\n%s", "=" * 52)
        logger.info("  Model Comparison  |  primary metric: %s", primary_metric)
        logger.info("%s", "=" * 52)
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1].get(primary_metric, 0),
            reverse=True,
        )
        for name, metrics in sorted_results:
            score = metrics.get(primary_metric, float("nan"))
            logger.info("  %-14s  %s = %.4f", name.upper(), primary_metric, score)

        best_name, best_metrics = sorted_results[0]
        logger.info("%s", "=" * 52)
        logger.info(
            "✓ Best model: %s  (%s = %.4f)",
            best_name.upper(), primary_metric, best_metrics[primary_metric],
        )

        # Persist best model if requested
        if self.save_artifacts:
            from scripts.utils import save_model
            Path("models").mkdir(exist_ok=True)
            save_path = f"models/{best_name}_best.pkl"
            save_model(self.models[best_name], save_path)
            logger.info("├─ Best model saved → %s", save_path)

    # ── Stage 5: Visualise ───────────────────────────────────────────────────

    def visualize_results(self) -> None:
        logger.info("── STAGE 5 | Visualizations ─────────────────────────────")

        visualizer = Visualizer(save=False, figsize=(14, 10))
        logger.info("   Visualizer ready  (save=False)")

        # Regression diagnostics for the best model
        if self.task == "regression" and self.results:
            best_name = max(self.results, key=lambda n: self.results[n].get("R2 Score", 0))
            best_model = self.models[best_name]
            y_pred = best_model.predict(self.X_test)

            logger.info("├─ Actual vs predicted  (%s)", best_name.upper())
            visualizer.actual_vs_predicted(self.y_test, y_pred)

            logger.info("├─ Residual plot  (%s)", best_name.upper())
            visualizer.residual_plot(self.y_test, y_pred)

        logger.info("✓ Visualizations complete")

    # ── Orchestrator ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute every configured pipeline stage in order."""
        banner = f" ML Pipeline | task={self.task} | target='{self.target}' "
        logger.info("\n%s", "=" * 60)
        logger.info(banner.center(60))
        logger.info("%s\n", "=" * 60)

        try:
            self.load_and_explore()
            self.preprocess()
            self.train_models()
            if self.tune:
                self.tune_models()
            self.evaluate_models()
            self.visualize_results()

            logger.info("\n%s", "=" * 60)
            logger.info("  ✓ PIPELINE COMPLETED SUCCESSFULLY".center(60))
            logger.info("%s\n", "=" * 60)

        except Exception as exc:
            logger.error("✗ Pipeline failed: %s", exc, exc_info=True)
            raise


# ── CLI ──────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="General-purpose ML pipeline — regression or classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",     required=False, help="Path to dataset file")
    p.add_argument("--target",   required=False, help="Target column name")
    p.add_argument("--task",     default="regression", choices=["regression", "classification"])
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--impute",   default="median", choices=["median", "mean", "mode"])
    p.add_argument("--outliers", default="cap",    choices=["cap", "remove"])
    p.add_argument("--scaling",  default="standard", choices=["standard", "minmax", "robust"])
    p.add_argument("--tune",     action="store_true", help="Enable hyperparameter tuning")
    p.add_argument("--tune-method", default="grid", choices=["grid", "random", "bayesian"])
    p.add_argument("--tune-cv",  type=int, default=5)
    p.add_argument("--save",     action="store_true", help="Save best model & preprocessor")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--config",   help="JSON config file (overrides other flags)")
    return p


def _config_from_file(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Config file takes precedence; missing keys fall back to CLI / defaults
    cfg: dict = {}
    if args.config:
        cfg = _config_from_file(args.config)
        logger.info("Config loaded from %s", args.config)

    data_path = cfg.get("data")     or args.data
    target    = cfg.get("target")   or args.target

    if not data_path or not target:
        parser.error("--data and --target are required (or provide --config)")

    pipeline = MLPipeline(
        data_path       = data_path,
        target          = target,
        task            = cfg.get("task",        args.task),
        test_size       = cfg.get("test_size",   args.test_size),
        impute_strategy = cfg.get("impute",      args.impute),
        outlier_method  = cfg.get("outliers",    args.outliers),
        scaling_method  = cfg.get("scaling",     args.scaling),
        tune            = cfg.get("tune",        args.tune),
        tune_method     = cfg.get("tune_method", args.tune_method),
        tune_cv         = cfg.get("tune_cv",     args.tune_cv),
        save_artifacts  = cfg.get("save",        args.save),
        random_state    = cfg.get("seed",        args.seed),
    )
    pipeline.run()


if __name__ == "__main__":
    main()