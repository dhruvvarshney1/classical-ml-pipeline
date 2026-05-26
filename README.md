# ML Pipeline — Production-Grade Revamp

## Project Structure

```
project/
├── data/
│   ├── raw/            ← place your input CSV / Parquet / Excel here
│   └── processed/
├── logs/               ← rotating log files (auto-created)
├── models/             ← saved model and preprocessor .pkl files
├── outputs/            ← run summary JSON
├── reports/
│   └── figures/        ← all saved plots
├── scripts/
│   ├── config.py       ← ALL configuration lives here
│   ├── logger.py       ← centralized rotating logger
│   ├── main.py         ← entry point  →  python scripts/main.py
│   ├── loader.py       ← data loading, splitting, target transforms
│   ├── preprocessing.py← leakage-safe preprocessing pipeline
│   ├── model.py        ← estimator wrapper + extended registry
│   ├── tune.py         ← GridSearch / RandomSearch / BayesSearch
│   ├── eval.py         ← regression + classification metrics
│   ├── visualize.py    ← diagnostic plots
│   └── utils.py        ← persistence, experiment tracking
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Edit scripts/config.py to point to your dataset and set target column
python scripts/main.py
```

## Configuration

**All pipeline behaviour is controlled by `scripts/config.py`.**
No other file needs to be edited for normal use.

Key settings:

| Section | What it controls |
|---------|-----------------|
| `DataConfig` | Dataset path, target column, columns to drop |
| `PreprocessConfig` | Imputation, scaling, encoding, outlier handling, feature selection |
| `SplitConfig` | Train/test ratio, random state |
| `ModelConfig` | Algorithm (ridge/lasso/rf/gbm/…), initial params |
| `TuningConfig` | Enable/disable tuning, search method, CV folds, param grids |
| `EvalConfig` | Which metrics to compute |
| `VizConfig` | Which plots to generate and save |
| `PipelineConfig` | Enable/disable individual stages |

### Switching models (no code change required)

```python
# In config.py
model: ModelConfig = field(default_factory=lambda: ModelConfig(algo_key="gbm"))
```

Available keys: `linear`, `ridge`, `lasso`, `elasticnet`, `rf`, `gbm`

### Disabling tuning

```python
tuning: TuningConfig = field(default_factory=lambda: TuningConfig(enabled=False))
```

## Data Leakage Prevention

All fixes are documented in `AUDIT_REPORT.md`.  Key guarantees:

1. `Preprocessor.fit_transform()` is called **only on X_train**.
2. `Preprocessor.transform()` applies **stored** statistics — never re-fits.
3. `drop_missing` column list is fixed at fit time.
4. Outlier imputation uses **training-set median** only.
5. If a log transform is applied to the target, predictions are inverse-transformed
   before evaluation via `DataLoader.inverse_transform_target()`.

## Adding a New Model

1. Add the class to `REGRESSION_MODELS` in `config.py`.
2. Add a default param grid to `DEFAULT_PARAM_GRIDS` in `config.py`.
3. Set `CFG.model.algo_key` to the new key.
4. Run `python scripts/main.py`.  No other changes needed.
