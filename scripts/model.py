from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from config import CFG, REGRESSION_MODELS, CLASSIFICATION_MODELS
from logger import get_logger

logger = get_logger(__name__)


class Model:
    def __init__(self, name: str, algo_key: str, initial_params: dict = None):
        self.name = name
        self.algo_key = algo_key
        params = initial_params or {}
        # Select registry based on task type
        registry = CLASSIFICATION_MODELS if CFG.evaluation.task == "classification" else REGRESSION_MODELS
        if algo_key not in registry:
            fallback = next(iter(registry))
            logger.warning(
                "algo_key '%s' not found in %s registry. Falling back to '%s'.",
                algo_key, CFG.evaluation.task, fallback,
            )
            algo_key = fallback
            self.algo_key = algo_key
        self.estimator = registry[algo_key](**params)

    def fit(self, X, y):
        # Automatically transform target if log1p config toggle is set (regression only)
        if CFG.evaluation.task == "regression" and CFG.data.target_transform == "log1p":
            y = np.log1p(y)
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        predictions = self.estimator.predict(X)
        # Safely convert target predictions back to normal AQI scales for regression
        if CFG.evaluation.task == "regression" and CFG.data.target_transform == "log1p":
            predictions = np.expm1(predictions)

        # Apply custom business decision pipeline overrides if enabled
        if CFG.decision.enabled:
            if isinstance(X, pd.DataFrame) and CFG.decision.rule_column in X.columns:
                mask = (X[CFG.decision.rule_column] == CFG.decision.rule_value).values
                predictions[mask] = CFG.decision.override_value

        return predictions

    # =========================================================================
    # PARAMETER MANAGEMENT
    # =========================================================================

    def get_params(self) -> dict:
        """Return current hyperparameter dict."""
        return self.estimator.get_params()

    def set_params(self, **params) -> "Model":
        """Update hyperparameters and return self."""
        self.estimator.set_params(**params)
        return self

    def clone(self):
        """Return an unfitted clone of the underlying estimator."""
        return clone(self.estimator)

    # =========================================================================
    # INTROSPECTION
    # =========================================================================

    @property
    def is_fitted_(self) -> bool:
        """Explicit flag to check if the model has been fitted."""
        try:
            check_is_fitted(self.estimator)
            return True
        except:
            return False

    @property
    def coef_(self):
        """Coefficient vector (linear models only)."""
        if hasattr(self.estimator, "coef_"):
            return self.estimator.coef_
        raise AttributeError(f"'{self.algo_key}' does not expose coef_.")

    @property
    def feature_importances_(self):
        """Feature importances (tree-based models only)."""
        if hasattr(self.estimator, "feature_importances_"):
            return self.estimator.feature_importances_
        raise AttributeError(f"'{self.algo_key}' does not expose feature_importances_.")

    def __repr__(self) -> str:
        return f"Model(name={self.name!r}, algo={self.algo_key!r}, fitted={self.is_fitted_})"