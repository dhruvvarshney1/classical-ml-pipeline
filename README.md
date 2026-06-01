# Classical ML Pipeline — Production-Grade Framework

A highly modular, leakage-safe, configuration-driven machine learning pipeline implementing the complete 10-step classical ML workflow. Cleanly designed for rapid experimentation and verified to exit instantly without hangs on Windows terminal runs.

---

## Project Structure

```
polestar_analytics/
├── data/                 ← place your input CSV files here
│   ├── titanic_train.csv
│   └── titanic_test.csv
├── logs/                 ← rotating log files (auto-created)
│   └── pipeline.log
├── models/               ← saved model and preprocessor .pkl files
│   ├── model.pkl
│   └── preprocessor.pkl
├── outputs/              ← run summaries and Kaggle submissions
│   ├── last_run.json
│   └── submission.csv    ← dynamic Kaggle submission output
├── reports/
│   ├── run_report.md     ← automatically generated Markdown run report
│   └── figures/          ← automatically generated diagnostic plots
├── scripts/              ← modular pipeline stage utilities
│   ├── cv_metrics.py     ← cross-validation fold report
│   ├── eval.py           ← ROC-AUC / MAE / RMSE evaluation
│   ├── feature_engineering.py ← skew correction (log1p/boxcox/yeo-johnson)
│   ├── loader.py         ← loading, split, target-transform helpers
│   ├── preprocessing.py  ← leakage-safe preprocessing pipeline
│   ├── model.py          ← baseline algorithms registry
│   ├── visualize.py      ← matplotlib & seaborn visualizations
│   └── utils.py          ← model persistence & tracking
├── config.py             ← ALL pipeline configurations
├── main.py               ← entry point: python main.py
├── logger.py             ← rotating centralized logger setup
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute pipeline end-to-end
python main.py
```

---

## Zero-Code Dataset Switching

The pipeline is completely dynamic. To switch from original **Titanic** to **Spaceship Titanic** (or any other classification dataset), simply update `config.py`:

```python
# In config.py -> DataConfig
@dataclass
class DataConfig:
    raw_data_path: Path = DATA_DIR / "spaceship_titanic_train.csv"
    test_data_path: Path = DATA_DIR / "spaceship_titanic_test.csv"
    processed_data_path: Path = DATA_DIR / "processed"
    target_column: str = "Transported"  # Automatically aligns the target
    columns_to_drop: list[str] = field(default_factory=lambda: [
        "PassengerId", "Name", "Ticket", "Cabin"
    ])
```

---

## Pipeline Features

### 1. Kaggle Submission Generation Stage
When `test_data_path` is configured and present on disk, the pipeline automatically:
- Loads the unlabelled raw Kaggle test dataset.
- Preserves unique passenger IDs before dropping features.
- Applies the exact feature cleaning (`columns_to_drop`) and preprocessor parameters learned exclusively from training data.
- Generates predictions via `model.predict()` (which automatically respects log-exp transformations, scaling, and custom business override rules).
- Outputs the finalized submission file cleanly to `outputs/submission.csv` with a dynamically mapped target header (e.g. `PassengerId,Transported`).

### 2. Full 10-Step Workflow Coverage
- **EDA Checkpoints**: Logs statistical summaries and saves distributions/correlations before splitting.
- **Leakage-Safe Scaling/Encoding**: `Preprocessor` fits ONLY on the training split, applying stored statistics to test and submission sets.
- **Dynamic Skew Correction**: Automatically applies log1p, Box-Cox, or Yeo-Johnson transforms to highly skewed continuous numerical variables.
- **Hyperparameter Tuning**: Seamlessly executes GridSearchCV or RandomizedSearchCV with cross-validation.
- **Validation Comparisons**: Computes ROC-AUC (binary & multi-class OvR) and warns you if test set performance drops more than a configured threshold (overfitting checkpoint).

### 3. Stability and Speed
- Protected against joblib process hangs on Windows terminals by explicitly killing Loky process executors at pipeline exit.
- Visualizations automatically save to disk in headless/non-interactive mode (`CFG.viz.interactive = False`) to prevent terminal blocks.
