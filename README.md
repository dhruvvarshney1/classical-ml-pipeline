# Polestar Analytics - General-Purpose ML Pipeline

## Project Overview
Production-ready, highly configurable ML pipeline that supports any tabular regression or classification task via CLI arguments.

**Dataset Example:** 1,275 observations × 21 features (CSV format)
**Target Example:** AQI (range 0-556)
**Current Best Model (AQI):** Lasso Regression (R² = 0.3539)

---

## Directory Structure
```
polestar_analytics/
├── main.py                          # General-purpose MLPipeline orchestrator & CLI
├── data/
│   └── aqi_data.csv                # 1,275 daily AQI records (2014-2017)
├── scripts/
│   ├── loader.py                   # Data loading/saving with multi-format support
│   ├── preprocessing.py            # Stateful data cleaning & feature engineering
│   ├── model.py                    # Extensible MODEL_REGISTRY pattern
│   ├── eval.py                     # Comprehensive metric computation
│   ├── visualize.py                # EDA & diagnostic plotting
│   ├── utils.py                    # ModelTracker, model/preprocessor serialization
│   └── tune.py                     # Configurable hyperparameter tuning module
├── logs/
│   ├── tuning_results.csv           # Tuning outcomes and params
│   └── model_performance.csv        # Timestamped experiment tracking (auto-created)
└── models/
    └── [saved artifacts]           # Trained models & preprocessors (auto-created)
```

---

## File Specifications

### main.py - General-Purpose ML Pipeline & CLI
**Purpose:** End-to-end ML workflow supporting arbitrary datasets, models, configurations, and tuning.
**Class:** `MLPipeline`

**6-Stage Workflow:**
1. `load_and_explore()` - Load dataset, describe statistics, and validate target.
2. `preprocess()` - Missing values, outlier management, categorical encoding, Train/Test split, scaling.
3. `train_models()` - Batch fit models defined in `TASK_MODELS` routing dictionary.
3b. `tune_models()` - Optional hyperparameter search matching user config. Re-fits estimators with optimal hyperparameters.
4. `evaluate_models()` - Automatically switch context between regression (R²) & classification (F1).
5. `visualize_results()` - Execute model diagnostic visualizer.

**Dependencies:** Imports from scripts/ directory (loader, preprocessor, model, eval, visualize)
**Current Config:** Visualization disabled (save=False)

### scripts/loader.py - Data I/O
**Key Methods:**
- `load_data(path)` - Auto-detect format (CSV, XLSX, JSON, Parquet)
- `save_data(df, path)` - Export to CSV/Excel/JSON/Parquet
- `feature_target_split(df, target)` - Separate X, y
- `train_test_split_data(X, y, test_size=0.2, random_state=42)` - Fixed-seed split

**New Feature:** `save_data()` supports multi-format export with format auto-detection

### scripts/preprocessing.py - Data Transformation
**Stateful Architecture:** Fitted scalers/imputers stored as instance attributes (prevents train-test leakage)
**Class:** `Preprocessor`

**Core Methods:**
- `fill_missing(df, strategy='median')` - Handle numeric and categorical nulls
- `handle_outliers(df, method='cap', strategy='iqr')` - IQR-based outlier handling
- `scale_features(X, method='standard')` - StandardScaler, MinMaxScaler, RobustScaler, Normalizer
- `encode_categorical(df, drop_first=True)` - One-hot encoding
- `detect_outliers_iqr()`, `detect_outliers_zscore()` - Outlier detection utilities

**Pipeline Usage:** Outliers removed with method='remove', features scaled with method='standard'

### scripts/model.py - Extensible Model Registry
**Architecture:** MODEL_REGISTRY dictionary pattern for dynamic algorithm loading
**Class:** `BaseModel` (alias: `RegressionModels` for backward compatibility)

**MODEL_REGISTRY:**
```python
MODEL_LIST = {
    'linear': LinearRegression,
    'ridge': Ridge,
    'lasso': Lasso
}
```

**Key Methods:**
- `__init__(algo, **kwargs)` - Dynamic hyperparameter passing
- `fit(X, y)` - Train model with fitted state tracking
- `predict(X)` - Predictions with validation
- Prepared interfaces for `predict_proba()`, `feature_importances_` (for future classification/tree models)

**Extensibility:** Add models by importing and updating MODEL_LIST dict (no code modification needed)

### scripts/eval.py - Model Evaluation
**Class:** `Evaluator` (static methods)

**Methods:**
- `eval_reg(y_true, y_pred)` - Returns dict: MAE, MAPE, MSE, RMSE, R²
- `eval_class(y_true, y_pred)` - Classification metrics (Accuracy, Precision, Recall, F1)
- Formatted metric table printing

### scripts/visualize.py - Visualization
**Class:** `Visualizer(save=False, style='whitegrid', figsize=(10,6))`

**EDA Methods:** histplot(), boxplot(), scatterplot(), pairplot(), heatmap()
**Correlation:** target_correlation(X, y, top_n=10)
**Regression Diagnostics:** actual_vs_predicted(), residual_plot(), qq_plot()
**Classification:** confusion_matrix_plot(), roc_curve_plot()
**Advanced:** feature_importance(), plotly_scatter() (optional Plotly support)

**Current Config:** save=False (no disk writes per user requirement)

### scripts/utils.py - Experiment Tracking & Model Serialization
**ModelTracker Class:**
- `record_performance(model_name, metrics, params=None, notes="")` - Log with timestamp to CSV
- `get_performance_history(model_name=None)` - Retrieve past records
- `get_best_model(metric='R2', higher_is_better=True)` - Find best performer
- `print_summary()` - Display history table
- `clear_history(confirm=True)` - Delete all records (with confirmation)

**Storage:** `logs/model_performance.csv` (auto-created) with columns:
timestamp, model_name, R2, RMSE, MAE, MAPE, MSE, param_*, notes

**Functions:**
- `save_model(model, filepath)` - Serialize model to pkl
- `load_model(filepath)` - Deserialize model
- `save_preprocessor(preprocessor, filepath)` - Serialize preprocessor
- `load_preprocessor(filepath)` - Deserialize preprocessor

**Dependencies:** joblib (for serialization)

### scripts/tune.py - Hyperparameter Tuning Module
**Class:** `HyperparameterTuner`
- `tune(X_train, y_train)`: Executed exhaustively using parameters supplied by `DEFAULT_PARAM_GRIDS`.
- Supports `GridSearchCV`, `RandomizedSearchCV`, or Bayesian via scikit-optimize.
- Writes search output configuration efficiently to `logs/tuning_results.csv`.

### notebooks/02_aqi.ipynb - Interactive Development
**8 Cells:**
1. Import & sys.path setup (allows access to parent scripts/ directory)
2. Load & explore data
3. Preprocess with handle_outliers(method='remove')
4. EDA visualizations (Visualizer with save=False)
5. Ridge model training (alpha=0.001)
6. Statsmodels OLS with sm.add_constant() for proper intercept
7. Ridge evaluation metrics
8. Diagnostic plots (actual_vs_predicted, residual_plot, qq_plot)

**Key Setup:** Cell 1 includes `sys.path.insert(0, str(Path.cwd().parent))` for module imports
**Current State:** All 8 cells functional and tested

---

## Installation & Setup

### 1. Environment Setup
```bash
cd polestar_analytics
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy statsmodels joblib
```

### 3. Directory Initialization
Directories auto-created on first run:
- `logs/` - ModelTracker creates model_performance.csv
- `models/` - Artifact storage for save_model/save_preprocessor

### 4. Data File
Place `aqi_data.csv` in `data/` directory (1,275 rows × 21 columns)

---

## Running the Pipeline

### Option 1: Command Line (CLI)
Fully automated configuration passing flags.

```bash
# General Regression (AQI Example)
python main.py --data data/aqi_data.csv --target AQI --task regression --tune

# Classification 
python main.py --data data/iris.csv --target species --task classification

# Save artifacts + tune from CLI
python main.py --data data/aqi_data.csv --target AQI --tune --save
```

### Option 2: Programmatic Usage
```python
from main import MLPipeline

pipeline = MLPipeline(
    data_path  = "data/aqi_data.csv",
    target     = "AQI",
    task       = "regression",       
    test_size  = 0.2,
    tune       = True,
)
pipeline.run()
```

---

## Model Performance Tracking

### Record Experiment
```python
from scripts.utils import ModelTracker

ModelTracker.record_performance(
    model_name='ridge',
    metrics={'R2': 0.3535, 'RMSE': 70.99, 'MAE': 50.60},
    params={'alpha': 1.0},
    notes='Initial run with IQR outlier removal'
)
```

### Query History
```python
# All records
history = ModelTracker.get_performance_history()

# Specific model
ridge_history = ModelTracker.get_performance_history(model_name='ridge')

# Best model
best = ModelTracker.get_best_model(metric='R2', higher_is_better=True)

# Print summary
ModelTracker.print_summary()

# Clear history
ModelTracker.clear_history(confirm=True)
```

---

## Extensibility Points

### Add New Regression Model
```python
# In scripts/model.py, add to MODEL_REGISTRY:
from sklearn.ensemble import RandomForestRegressor

MODEL_LIST['random_forest'] = RandomForestRegressor

# Then use in pipeline:
pipeline.train_models()  # Automatically trains new model
```

### Add New Preprocessing Step
```python
# In preprocessing.py Preprocessor class:
def engineer_features(self, df):
    df['temp_squared'] = df['temperature'] ** 2
    df['temp_humidity'] = df['temperature'] * df['humidity']
    return df
```

### Save/Load Trained Models
```python
from scripts.utils import save_model, load_model, save_preprocessor, load_preprocessor

# After training:
save_model(best_model, 'models/ridge_aqi.pkl')
save_preprocessor(preprocessor, 'models/preprocessor.pkl')

# Later, for prediction:
model = load_model('models/ridge_aqi.pkl')
preprocessor = load_preprocessor('models/preprocessor.pkl')
predictions = model.predict(preprocessor.scale_features(X_new))
```

---

## Key Features

✓ **Stateful Preprocessing** - Fitted scalers stored to prevent data leakage
✓ **Extensible Models** - Add algorithms via MODEL_REGISTRY dict
✓ **Experiment Tracking** - Timestamped performance logging to CSV
✓ **Multi-Format Data I/O** - CSV, Excel, JSON, Parquet support
✓ **Comprehensive Evaluation** - Regression metrics (MAE, RMSE, R², MAPE, MSE)
✓ **Interactive Notebooks** - Jupyter-ready with sys.path configuration
✓ **Artifact Serialization** - Save/load models and preprocessors via joblib
✓ **No File Saving** - Visualization disabled by default (save=False)

---

## Current Best Model

**Algorithm:** Ridge Regression (L2 regularization)
**Hyperparameters:** α = 1.0 (notebook experiments with α = 0.001)
**Performance (80-20 split, 255 test samples):**
- R² = 0.3535
- RMSE = 70.99
- MAE = 50.60
- MAPE = ~15-18%

**Preprocessing:** IQR-based outlier removal + StandardScaler normalization

---

## Future Enhancements

- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Cross-validation (k-fold) for robust metrics
- [ ] Feature engineering (polynomial, interactions, rolling stats)
- [ ] Ensemble models (Random Forest, XGBoost, LightGBM)
- [ ] Neural networks for non-linear patterns
- [ ] Automated model selection based on ModelTracker history
- [ ] Production deployment (API, containerization)

---

## Workspace Recreation Checklist

To recreate this workspace:

1. ✓ Create directory structure: `polestar_analytics/` with subdirs `data/`, `scripts/`, `notebooks/`
2. ✓ Place `aqi_data.csv` in `data/` directory
3. ✓ Copy all Python files to `scripts/`:
   - loader.py, preprocessing.py, model.py, eval.py, visualize.py, utils.py
4. ✓ Copy `main.py` to root directory
5. ✓ Create/copy notebooks:
   - 02_aqi.ipynb with 8 cells including sys.path configuration
6. ✓ Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn scipy statsmodels joblib`
7. ✓ Run pipeline: `python main.py`
8. ✓ Verify output: Exit Code 0, model performance logged to `logs/model_performance.csv`

All directories (`logs/`, `models/`) are auto-created on first run.

---

**Last Updated:** May 25, 2026
**Status:** Production-ready pipeline with experiment tracking
