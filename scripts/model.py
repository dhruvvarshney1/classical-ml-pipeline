import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso


class RegressionModels:

    def __init__(self, algo='linear', alpha=1.0):
        self.algo = algo
        self.alpha = alpha
        self.is_fitted_ = False
        self._init_model()


    def _init_model(self):

        if self.algo == 'linear':
            self.model = LinearRegression()
        elif self.algo == 'ridge':
            self.model = Ridge(alpha=self.alpha)
        elif self.algo == 'lasso':
            self.model = Lasso(alpha=self.alpha)
    
    def fit(self, X, y):

        self.model.fit(X, y)
        self.is_fitted_ = True
        self._n_features_in_ = X.shape[1]
        return self
    
    def predict(self, X):

        if not self.is_fitted_:
            raise ValueError(
                "Model must be fitted before making predictions. Fit the model first."
            )
        return self.model.predict(X)
    
    @property
    def coef_(self):

        if not self.is_fitted_:
            raise ValueError("Model has not been fitted yet.")
        return self.model.coef_
    
    @property
    def intercept_(self):

        if not self.is_fitted_:
            raise ValueError("Model has not been fitted yet.")
        return self.model.intercept_
