from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from config import CFG, REGRESSION_MODELS
from logger import get_logger

logger = get_logger(__name__)


class Model:
    def __init__(self, name: str, algo_key: str, initial_params: dict = None):
        self.name = name
        self.algo_key = algo_key
        params = initial_params or {}
        # Initializes pure scikit-learn model class directly from registry
        self.estimator = REGRESSION_MODELS[algo_key](**params)

    def fit(self, X, y):
        # Automatically transform target if log1p config toggle is set
        if CFG.data.target_transform == "log1p":
            y = np.log1p(y)
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        predictions = self.estimator.predict(X)
        # Safely convert target predictions back to normal AQI scales
        if CFG.data.target_transform == "log1p":
            predictions = np.expm1(predictions)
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