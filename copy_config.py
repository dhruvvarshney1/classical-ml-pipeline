from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# =============================================================================
# PATHS
# =============================================================================

ROOT_DIR: Path = Path(__file__).parent
DATA_DIR: Path = ROOT_DIR / "data"
LOGS_DIR: Path = ROOT_DIR / "logs"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"


# =============================================================================
# GLOBAL REPRODUCIBILITY
# =============================================================================

RANDOM_STATE: int = 42


# =============================================================================
# MODEL REGISTRY
# — shared by model.py, tune.py, and config
# =============================================================================

REGRESSION_MODELS: dict[str, type] = {
    "linear":   LinearRegression,
    "ridge":    Ridge,
    "lasso":    Lasso,
    "elasticnet": ElasticNet,
    # "rf":       RandomForestRegressor,
    # "gbm":      GradientBoostingRegressor,
}


# =============================================================================
# DEFAULT PARAMETER GRIDS FOR TUNING
# =============================================================================

DEFAULT_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "linear": {},   # No hyperparameters
    "ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        "max_iter": [2000],
    },
    "elasticnet": {
        "alpha":    [0.01, 0.1, 1.0, 10.0],
        "l1_ratio": [0.1, 0.5, 0.7, 0.9],
        "max_iter": [2000],
    },
    # "rf": {
    #     "n_estimators": [100, 200],
    #     "max_depth":    [None, 10, 20],
    #     "min_samples_split": [2, 5],
    # },
    # "gbm": {
    #     "n_estimators":  [100, 200],
    #     "learning_rate": [0.05, 0.1, 0.2],
    #     "max_depth":     [3, 5],
    # },
}

DEFAULT_CV_FOLDS: int = 5


# =============================================================================
# DATA CONFIGURATION
# =============================================================================

@dataclass
class DataConfig:
    """All data-related paths and column definitions."""

    # -- Paths --
    raw_data_path: Path = DATA_DIR / "raw" / "aqi_data.csv"
    # processed_data_path: Path = DATA_DIR / "processed"

    # -- Column definitions (set to None = auto-detect) --
    target_column: str = "AQI"
    columns_to_drop: list[str] = field(default_factory=list)
    categorical_columns: list[str] | None = None   # None → auto-detect
    numerical_columns:   list[str] | None = None   # None → auto-detect
    datetime_columns:    list[str] | None = None

    # -- Target transform --
    target_transform: str | None = None    # "log" | None


# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

@dataclass
class PreprocessConfig:
    """Controls every preprocessing decision."""

    # -- Missing values --
    impute_strategy: str = "mean"        # "mean" | "median" | "most_frequent"
    drop_missing_thresh: float | None = 0.5  # Drop cols with >50% nulls; None = skip

    # -- Outliers --
    outlier_method: str | None = "cap"     # "cap" | "remove" | "impute" | None
    outlier_strategy: str = "iqr"          # "iqr" | "zscore"

    # -- Scaling --
    scaling_method: str | None = "standard"  # "standard" | "minmax" | "robust" | "normalize" | None
    scale_columns: list[str] | None = None   # None → all numeric

    # -- Encoding --
    encode_method: str = "onehot"          # "onehot" | "label" | "none"
    drop_first: bool = True                # Drop first dummy to avoid multicollinearity

    # -- Feature selection --
    variance_threshold: float | None = 0.0    # Drop zero-variance features; None = skip
    correlation_threshold: float | None = 0.95 # Drop highly correlated pairs; None = skip


# =============================================================================
# SPLITTING CONFIGURATION
# =============================================================================

@dataclass
class SplitConfig:
    """Train/validation/test split settings."""

    test_size: float = 0.2
    shuffle: bool = True
    random_state: int = RANDOM_STATE
    stratify: bool = False          # Set True for classification


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Which model to use and its initial parameters."""

    algo_key: str = "ridge"              # Key into REGRESSION_MODELS
    initial_params: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# TUNING CONFIGURATION
# =============================================================================

@dataclass
class TuningConfig:
    """Hyperparameter search settings."""

    enabled: bool = True
    method: str = "random"              # "grid" | "random" | "bayesian"
    cv_folds: int = DEFAULT_CV_FOLDS
    scoring: str = "neg_root_mean_squared_error"
    n_iter: int = 30                    # RandomizedSearch iterations
    n_jobs: int = -1
    verbose: int = 0
    random_state: int = RANDOM_STATE
    time_series: bool = False
    param_grids: dict[str, dict[str, list[Any]]] = field(
        default_factory=lambda: DEFAULT_PARAM_GRIDS
    )
    tune_all: bool = False              # If True, tune every model in registry


# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

@dataclass
class EvalConfig:
    """Controls which metrics are computed and reported."""

    task: str = "regression"            # "regression" | "classification"

    # Regression metrics toggles
    compute_mae:     bool = True
    compute_mse:     bool = True
    compute_rmse:    bool = True
    compute_mape:    bool = True
    compute_r2:      bool = True
    compute_adj_r2:  bool = True
    compute_ev:      bool = True        # Explained Variance

    # Classification metric toggles
    compute_accuracy:  bool = True
    compute_precision: bool = True
    compute_recall:    bool = True
    compute_f1:        bool = True
    compute_roc_auc:   bool = True

    # Residual analysis
    residual_analysis: bool = True


# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

@dataclass
class VizConfig:
    """Controls all plot output."""

    enabled: bool = True
    save: bool = True
    figures_dir: Path = FIGURES_DIR
    figsize: tuple[int, int] = (10, 6)
    dpi: int = 100
    style: str = "whitegrid"
    interactive: bool = False           # Use Plotly when True

    # Which plots to generate
    plot_distributions:  bool = True
    plot_correlation:    bool = True
    plot_residuals:      bool = True
    plot_actual_vs_pred: bool = True
    plot_feature_imp:    bool = True
    plot_confusion_matrix: bool = True  # Classification only


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

@dataclass
class LoggingConfig:
    """Controls logger behaviour across the entire pipeline."""

    level: int = logging.INFO
    log_dir: Path = LOGS_DIR
    log_filename: str = "pipeline.log"
    max_bytes: int = 5 * 1024 * 1024   # 5 MB per file
    backup_count: int = 3
    console: bool = True
    file: bool = True
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt: str = "%Y-%m-%d %H:%M:%S"


# =============================================================================
# PIPELINE EXECUTION FLAGS
# =============================================================================

@dataclass
class PipelineConfig:
    """Enable / disable individual pipeline stages."""

    preprocess:          bool = True
    feature_selection:   bool = True
    tune:                bool = True
    evaluate:            bool = True
    visualize:           bool = True
    save_model:          bool = True
    save_preprocessor:   bool = True
    save_run_summary:    bool = True


# =============================================================================
# ARTIFACT PATHS
# =============================================================================

@dataclass
class ArtifactConfig:
    """Where trained artefacts are persisted."""

    model_path:        Path = MODELS_DIR / "model.pkl"
    preprocessor_path: Path = MODELS_DIR / "preprocessor.pkl"
    run_summary_path:  Path = OUTPUTS_DIR / "last_run.json"
    tuning_log_path:   Path = LOGS_DIR / "tuning_results.csv"
    performance_log_path: Path = LOGS_DIR / "model_performance.csv"


# =============================================================================
# ROOT CONFIG — single object imported everywhere
# =============================================================================

@dataclass
class Config:
    """Master config.  Import and use `CFG` below."""

    data:       DataConfig      = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    split:      SplitConfig     = field(default_factory=SplitConfig)
    model:      ModelConfig     = field(default_factory=ModelConfig)
    tuning:     TuningConfig    = field(default_factory=TuningConfig)
    evaluation: EvalConfig      = field(default_factory=EvalConfig)
    viz:        VizConfig       = field(default_factory=VizConfig)
    logging:    LoggingConfig   = field(default_factory=LoggingConfig)
    pipeline:   PipelineConfig  = field(default_factory=PipelineConfig)
    artifacts:  ArtifactConfig  = field(default_factory=ArtifactConfig)
    random_state: int           = RANDOM_STATE


# Singleton — import this everywhere
CFG = Config()
