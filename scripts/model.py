import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso

MODEL_LIST = {
    'linear': LinearRegression,
    'ridge': Ridge,
    'lasso': Lasso,
}
class RegressionModel:

    def __init__(self, algo='linear', **kwargs):
        self.algo = algo
        self.kwargs = kwargs
        self.is_fitted_ = False
        self.model = self._init_model()

    def _init_model(self):
        if self.algo not in MODEL_LIST:
            valid_models = list(MODEL_LIST.keys())
            raise ValueError(
                f"Algorithm '{self.algo}' is not recognized. "
                f"Available models: {valid_models}"
            )
        
        return MODEL_LIST[self.algo](**self.kwargs)
    
    def fit(self, X, y):
        self.model.fit(X, y)
        self.is_fitted_ = True

        if hasattr(X, 'shape'):
            self._n_features_in_ = X.shape[1]

        return self
    
    def _check_fitted(self):
        if not self.is_fitted_:
            raise ValueError(
                "Model must be fitted before making predictions. Fit the model first."
            )
            
    def predict(self, X):
        self._check_fitted()
        return self.model.predict(X)

    def get_params(self):
        return self.model.get_params()

    def set_params(self, **params):
        self.model.set_params(**params)
        return self

    def __repr__(self):
        return (
            f"RegressionModel("
            f"algo='{self.algo}', "
            f"kwargs={self.kwargs})"
        )

    @property
    def coef_(self):
        self._check_fitted()

        if hasattr(self.model, "coef_"):
            return self.model.coef_

        raise AttributeError(
            f"The '{self.algo}' model does not have a 'coef_' attribute."
        )
    
    @property
    def intercept_(self):
        self._check_fitted()

        if hasattr(self.model, "intercept_"):
            return self.model.intercept_

        raise AttributeError(
            f"The '{self.algo}' model does not have an 'intercept_' attribute."
        )
        
    @property
    def feature_importances_(self):
        """Used for tree-based models."""

        self._check_fitted()

        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_

        raise AttributeError(
            f"The '{self.algo}' model does not have a "
            f"'feature_importances_' attribute."
        )
    

class ClassificationModel:
    pass