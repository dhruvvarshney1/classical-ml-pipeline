from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet


# =============================================================================
# PATHS
# =============================================================================

# Repository root for this pipeline project.
ROOT_DIR: Path = Path(__file__).resolve().parent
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
# — Pure scikit-learn compatible regression models
# =============================================================================

REGRESSION_MODELS: dict[str, type] = {
    "linear":     LinearRegression,
    "ridge":      Ridge,
    "lasso":      Lasso,
    "elasticnet": ElasticNet,
}


# =============================================================================
# DEFAULT PARAMETER GRIDS FOR TUNING
# =============================================================================

DEFAULT_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "linear": {}, 
    "ridge": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "elasticnet": {
        "alpha":    [0.001, 0.01, 0.1, 1.0, 10.0],
        "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
    },
}

DEFAULT_CV_FOLDS: int = 5


# =============================================================================
# DATA CONFIGURATION
# =============================================================================

@dataclass
class DataConfig:
    raw_data_path: Path = DATA_DIR / "raw" / "aqi_data.csv"
    processed_data_path: Path = DATA_DIR / "processed"
    target_column: str = "AQI"
    columns_to_drop: list[str] = field(default_factory=list)
    
    # Target transforms ('log1p' implicitly triggers expm1 on predictions)
    target_transform: str | None = "log1p" 

    # Feature subsets derived from your notebook analysis
    redundant_features: list[str] = field(default_factory=lambda: [
        'tempHigh', 'tempLow', 'DPHigh', 'DPLow', 'humidityHigh', 
        'humidityLow', 'SLPHigh', 'SLPLow', 'visibilityHigh', 'visibilityLow'
    ])
    
    features_to_scale: list[str] = field(default_factory=lambda: [
        'tempAvg', 'humidityAvg', 'SLPAvg', 'visibilityAvg', 'windAvg', 'Rainfall', 'DPAvg'
    ])


# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

@dataclass
class FeatureEngineeringConfig:
    """Controls advanced structural features (Splines / Piecewise Segments)."""
    
    # Spline configurations
    use_splines: bool = True
    spline_n_knots: int = 4
    spline_degree: int = 3
    continuous_cols: list[str] = field(default_factory=lambda: [
        'tempAvg', 'humidityAvg', 'SLPAvg', 'visibilityAvg', 'windAvg', 'Rainfall'
    ])
    
    # Piecewise configurations
    use_piecewise: bool = True
    piecewise_threshold_col: str = "tempAvg"


# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

@dataclass
class PreprocessConfig:
    impute_strategy: str = "mean"
    drop_missing_thresh: float | None = 0.5
    outlier_method: str | None = "cap"
    outlier_strategy: str = "iqr"
    scaling_method: str | None = "standard"
    encode_method: str = "onehot"
    drop_first: bool = True
    scale_columns: list[str] | None = None
    variance_threshold: float | None = 0.0
    correlation_threshold: float | None = 0.95


# =============================================================================
# SPLITTING CONFIGURATION
# =============================================================================

@dataclass
class SplitConfig:
    test_size: float = 0.2
    shuffle: bool = True
    random_state: int = RANDOM_STATE
    stratify: bool = False


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    algo_key: str = "ridge"
    initial_params: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# TUNING CONFIGURATION
# =============================================================================

@dataclass
class TuningConfig:
    enabled: bool = True
    method: str = "grid"
    cv_folds: int = DEFAULT_CV_FOLDS
    scoring: str = "neg_root_mean_squared_error"
    n_iter: int = 30
    n_jobs: int = -1
    verbose: int = 0
    random_state: int = RANDOM_STATE
    time_series: bool = False
    param_grids: dict[str, dict[str, list[Any]]] = field(
        default_factory=lambda: DEFAULT_PARAM_GRIDS
    )
    tune_all: bool = False


# =============================================================================
# EVALUATION & ARTIFACTS (Unchanged Boilerplate structure)
# =============================================================================

@dataclass
class EvalConfig:
    task: str = "regression"
    compute_mae: bool = True
    compute_mse: bool = True
    compute_rmse: bool = True
    compute_mape: bool = True
    compute_r2: bool = True
    compute_adj_r2: bool = True
    compute_ev: bool = True
    residual_analysis: bool = True

@dataclass
class VizConfig:
    enabled: bool = True
    save: bool = True
    figures_dir: Path = FIGURES_DIR
    figsize: tuple[int, int] = (10, 6)
    dpi: int = 100
    style: str = "whitegrid"
    interactive: bool = False
    plot_distributions: bool = True
    plot_correlation: bool = True
    plot_residuals: bool = True
    plot_actual_vs_pred: bool = True
    plot_feature_imp: bool = True
    plot_confusion_matrix: bool = False

@dataclass
class LoggingConfig:
    level: int = logging.INFO
    log_dir: Path = LOGS_DIR
    log_filename: str = "pipeline.log"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3
    console: bool = True
    file: bool = True
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt: str = "%Y-%m-%d %H:%M:%S"

@dataclass
class PipelineConfig:
    preprocess: bool = True
    feature_selection: bool = True
    tune: bool = True
    evaluate: bool = True
    visualize: bool = True
    save_model: bool = True
    save_preprocessor: bool = True
    save_run_summary: bool = True

@dataclass
class ArtifactConfig:
    model_path: Path = MODELS_DIR / "model.pkl"
    preprocessor_path: Path = MODELS_DIR / "preprocessor.pkl"
    run_summary_path: Path = OUTPUTS_DIR / "last_run.json"
    tuning_log_path: Path = LOGS_DIR / "tuning_results.csv"
    performance_log_path: Path = LOGS_DIR / "model_performance.csv"


# =============================================================================
# MASTER ROOT CONFIG
# =============================================================================

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    random_state: int = RANDOM_STATE


CFG = Config()