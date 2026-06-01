from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False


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


CLASSIFICATION_MODELS: dict[str, type] = {
    "logistic":   LogisticRegression,
    "lda":        LinearDiscriminantAnalysis,
    "dt":         DecisionTreeClassifier,
    "rf":         RandomForestClassifier,
    "gbm":        GradientBoostingClassifier,
    # "svm": SVC,
    **({"xgb": XGBClassifier} if _XGB_AVAILABLE else {}),
}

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
    # --- Regression ---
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
    # --- Classification ---
    "logistic": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "max_iter": [1000],
    },
    "lda": {},  # no hyperparameters to tune
    "dt": {
        "max_depth":        [3, 4, 5, 7],
        "min_samples_split": [2, 5, 10],
    },
    "rf": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "gbm": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5],
    },
    "xgb": {
        "n_estimators":   [100, 200],
        "learning_rate":  [0.05, 0.1, 0.2],
        "max_depth":      [4, 6],
    },
    "svm": {
        "C":      [0.1, 1.0, 10.0],
        "kernel": ["rbf", "linear"],
        "gamma":  ["scale", "auto"],
    },
}

DEFAULT_CV_FOLDS: int = 5


# =============================================================================
# DATA CONFIGURATION
# =============================================================================

@dataclass
class DataConfig:
    raw_data_path: Path = DATA_DIR / "spaceship_titanic_train.csv"
    test_data_path: Path = DATA_DIR / "spaceship_titanic_test.csv"
    processed_data_path: Path = DATA_DIR / "processed"
    target_column: str = "Transported"
    # Drop ID columns and high-cardinality text that OHE would explode
    columns_to_drop: list[str] = field(default_factory=lambda: [
        "PassengerId", "Name", "Ticket", "Cabin",
    ])
    # Binary classification labels should not be transformed.
    target_transform: str | None = None 


# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

@dataclass
class FeatureEngineeringConfig:
    # Spline configurations
    use_splines: bool = False
    spline_n_knots: int = 4
    spline_degree: int = 3
    continuous_cols: list[str] = field(default_factory=list)
    
    # Piecewise configurations
    use_piecewise: bool = False
    piecewise_threshold_col: str | None = None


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

    # --- Step 5: Ordinal encoding ---
    # Map column name → ordered list of categories (low → high).
    # Only used when encode_method == "ordinal".
    # Example: {"education": ["high_school", "bachelor", "master", "phd"]}
    ordinal_columns: dict[str, list] = field(default_factory=dict)

    # --- Step 7: Skew correction ---
    # Columns with |skew| >= skew_threshold will be transformed.
    # Set to None to disable skew correction.
    skew_threshold: float | None = 1.0
    # "log1p" (safe for non-negative), "boxcox" (positive-only), or "yeo-johnson" (any sign)
    skew_transform: str = "log1p"


# =============================================================================
# SPLITTING CONFIGURATION
# =============================================================================

@dataclass
class SplitConfig:
    test_size: float = 0.2
    shuffle: bool = True
    random_state: int = RANDOM_STATE
    stratify: bool = True


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    algo_key: str = "logistic"
    initial_params: dict[str, Any] = field(default_factory=dict)
    # Set to True to include SVC in CLASSIFICATION_MODELS (slow on large datasets)
    use_svm: bool = False


# =============================================================================
# TUNING CONFIGURATION
# =============================================================================

@dataclass
class TuningConfig:
    enabled: bool = True
    # "grid"   = GridSearchCV (exhaustive, slow on large datasets / many models)
    # "random" = RandomizedSearchCV (fast, budget-controlled via n_iter)
    method: str = "random"
    cv_folds: int = DEFAULT_CV_FOLDS
    scoring: str = "f1_weighted"
    n_iter: int = 30          # number of random samples per model (random search only)
    n_jobs: int = -1
    verbose: int = 0
    random_state: int = RANDOM_STATE
    time_series: bool = False
    param_grids: dict[str, dict[str, list[Any]]] = field(
        default_factory=lambda: DEFAULT_PARAM_GRIDS
    )
    # False = tune only CFG.model.algo_key; True = tune all models in registry (slow)
    tune_all: bool = False


# =============================================================================
# EVALUATION & ARTIFACTS (Unchanged Boilerplate structure)
# =============================================================================

@dataclass
class EvalConfig:
    task: str = "classification"
    compute_mae: bool = False
    compute_mse: bool = False
    compute_rmse: bool = False
    compute_mape: bool = False
    compute_r2: bool = False
    compute_adj_r2: bool = False
    compute_ev: bool = False
    compute_accuracy: bool = True
    compute_precision: bool = True
    compute_recall: bool = True
    compute_f1: bool = True
    # Step 10: ROC-AUC (classification only)
    compute_roc_auc: bool = True
    residual_analysis: bool = True
    # Step 10: Warn if test metric drops more than this fraction vs best CV score
    val_test_drop_threshold: float = 0.05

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
    plot_residuals: bool = False
    plot_actual_vs_pred: bool = False
    plot_feature_imp: bool = True
    plot_confusion_matrix: bool = True
    # Step 10: ROC-AUC curve (classification only)
    plot_roc_curve: bool = True
    # Step 7: Before/after skew correction distributions
    plot_skew_correction: bool = False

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
    # Step 2: Run EDA (summary stats + plots) before splitting
    eda: bool = True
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
# DECISION PIPELINE CONFIGURATION
# =============================================================================

@dataclass
class DecisionConfig:
    enabled: bool = True
    rule_column: str = "prev_default"
    rule_value: float = 1.0
    override_value: float = 1.0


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
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    random_state: int = RANDOM_STATE


CFG = Config()


def _register_svm() -> None:
    """Inject SVC into the classification registry if use_svm is enabled."""
    if CFG.model.use_svm and "svm" not in CLASSIFICATION_MODELS:
        CLASSIFICATION_MODELS["svm"] = SVC
        DEFAULT_PARAM_GRIDS.setdefault("svm", {
            "C":      [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"],
            "gamma":  ["scale", "auto"],
        })


_register_svm()