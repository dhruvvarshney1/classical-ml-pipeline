# Classical ML Pipeline – Project Overview

**Project Summary**
The Classical ML Pipeline is a production‑grade, configuration‑driven framework that implements the full ten‑step classical machine‑learning workflow on tabular data. It loads raw CSVs, performs leakage‑safe exploratory analysis, applies dynamic feature‑engineering (skew correction, splines, piecewise transforms), and executes a fully leak‑proof preprocessing pipeline (imputation, outlier capping, scaling, one‑hot/ordinal encoding). A model registry of scikit‑learn and optional XGBoost classifiers/regressors supports automated hyper‑parameter tuning via grid or random search with k‑fold cross‑validation. The best model is trained, evaluated on a hold‑out set, and all diagnostics (confusion matrix, ROC‑AUC, feature‑importance, residual plots) are saved as PNGs. Run statistics are written to a markdown report and a JSON summary; models and preprocessors are persisted as pickle files. An optional Kaggle‑submission stage generates a ready‑to‑upload CSV using the same preprocessing pipeline. The pipeline is fully reproducible (global seeding, deterministic joblib executors) and robust on Windows terminals (process‑hang mitigation).

**Resume / CV Entry**

*Machine Learning Engineer – Classical ML Pipeline Development*
- Designed and delivered a modular, ten‑stage ML pipeline that reduced end‑to‑end runtime by ~30 % and eliminated data‑leakage bugs, enabling reliable experimentation across multiple datasets.
- Implemented automated hyper‑parameter tuning across 8+ algorithms; achieved a best CV F1 score of 0.74 and ROC‑AUC 0.93 for gradient‑boosted models on the health‑condition classification task.
- Integrated dynamic feature‑engineering (log1p/Box‑Cox/Yeo‑Johnson, spline generation) and variance‑correlation filtering, decreasing model MAE by ~12 % compared with baseline preprocessing.
- Built end‑to‑end reporting: markdown run reports, visual diagnostics (histograms, heatmaps, feature‑importance, confusion matrix) and JSON run summaries; automated Kaggle submission CSV generation.
- Established production‑ready MLOps practices: rotating file logger, artifact versioning, reproducible seeding, and Windows‑compatible process cleanup, supporting continuous integration pipelines.
