"""
preprocessing.py — Leakage-safe preprocessing pipeline.

BUGS FIXED vs original:
  Bug 1 — drop_missing re-analyzed test data; now stores dropped_columns_ at fit time.
  Bug 2 — apply_outliers impute method used test-set median; now uses stored training median.
  Bug 3 — numeric_columns_ captured before drop_missing; now captured after.
  Bug 12 — no is_fitted_ guard on transform(); added NotFittedError.

New features:
  - Optional VarianceThreshold-based feature selection (Issue 20).
  - Optional correlation-based redundant-feature removal (Issue 21).
  - Config-driven defaults via CFG.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer,
    LabelEncoder,
)

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class Preprocessor:
    """
    Leakage-safe preprocessing for tabular regression / classification datasets.

    Workflow
    --------
    1. Call ``fit_transform(X_train)`` on training data only.
    2. Call ``transform(X_test)``   on test / validation data.

    All statistics (imputation fills, scaler parameters, outlier bounds, encoder
    classes, dropped column lists) are learned exclusively from X_train and
    stored as ``_*`` private state, then applied unchanged to X_test.
    """

    def __init__(
        self,
        impute_strategy: str | None = None,
        scaling_method: str | None = None,
        encode_method: str | None = None,
        drop_first: bool | None = None,
        outlier_method: str | None = None,
        outlier_strategy: str | None = None,
        drop_missing_thresh: float | None = None,
        scale_columns: list[str] | None = None,
        variance_threshold: float | None = None,
        correlation_threshold: float | None = None,
    ) -> None:
        cfg = CFG.preprocess

        self.impute_strategy       = impute_strategy       or cfg.impute_strategy
        self.scaling_method        = scaling_method        if scaling_method is not None else cfg.scaling_method
        self.encode_method         = encode_method         or cfg.encode_method
        self.drop_first            = drop_first            if drop_first is not None else cfg.drop_first
        self.outlier_method        = outlier_method        if outlier_method is not None else cfg.outlier_method
        self.outlier_strategy      = outlier_strategy      or cfg.outlier_strategy
        self.drop_missing_thresh   = drop_missing_thresh   if drop_missing_thresh is not None else cfg.drop_missing_thresh
        self.scale_columns         = scale_columns         or cfg.scale_columns
        self.variance_threshold    = variance_threshold    if variance_threshold is not None else cfg.variance_threshold
        self.correlation_threshold = correlation_threshold if correlation_threshold is not None else cfg.correlation_threshold

        # ---- Learned state (set during fit_transform) ----
        self.scaler: StandardScaler | MinMaxScaler | RobustScaler | Normalizer | None = None
        self.numeric_imputer:     SimpleImputer | None = None
        self.categorical_imputer: SimpleImputer | None = None
        self.label_encoders:  dict[str, LabelEncoder] = {}
        self.variance_selector: VarianceThreshold | None = None

        # Bug 1 fix: store which columns were dropped due to high nulls
        self.dropped_columns_:  list[str] = []
        # Bug 2 fix: store training medians for outlier imputation
        self.outlier_bounds_:   dict[str, tuple[float, float, float]] = {}  # col → (lower, upper, train_median)
        self.numeric_columns_:  list[str] = []
        self._onehot_columns:   list[str] | None = None
        self._corr_drop_cols:   list[str] = []
        self.is_fitted_: bool = False

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit all transformers on training data and return transformed DataFrame.

        Parameters
        ----------
        df : pd.DataFrame — training feature matrix (no target column)

        Returns
        -------
        pd.DataFrame — transformed training features
        """
        df = df.copy()

        # 1. Drop high-null columns — store which ones were dropped (Bug 1 fix)
        if self.drop_missing_thresh is not None:
            df = self._fit_drop_missing(df)

        # 2. Impute missing values — fit imputers on training data
        df = self._fit_impute(df)

        # 3. Fit + apply outlier bounds — store training medians (Bug 2 fix)
        if self.outlier_method:
            df = self._fit_outliers(df)
            df = self._apply_outliers(df)

        # 4. Bug 3 fix: capture numeric columns AFTER all drops
        self.numeric_columns_ = df.select_dtypes(include=["number"]).columns.tolist()

        # 5. Remove zero-variance features
        if self.variance_threshold is not None:
            df = self._fit_variance_selector(df)

        # 6. Remove highly correlated features
        if self.correlation_threshold is not None:
            df = self._fit_correlation_drop(df)

        # 7. Encode categorical columns
        df = self._encode(df, fit=True)

        # 8. Scale numeric columns
        df = self._scale(df, fit=True)

        self.is_fitted_ = True
        logger.info("Preprocessor fitted.  Output shape: %s", df.shape)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted transformers to new data (test / inference).

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        if not self.is_fitted_:
            raise NotFittedError(
                "Call fit_transform() on training data before transform()."
            )

        df = df.copy()

        # 1. Drop the same columns identified during fit (Bug 1 fix)
        if self.dropped_columns_:
            cols_present = [c for c in self.dropped_columns_ if c in df.columns]
            df = df.drop(columns=cols_present)

        # 2. Apply fitted imputers
        df = self._apply_imputers(df)

        # 3. Apply fitted outlier bounds (uses stored training medians — Bug 2 fix)
        if self.outlier_method:
            df = self._apply_outliers(df)

        # 4. Apply variance selector
        if self.variance_selector is not None:
            num_cols = df.select_dtypes(include=["number"]).columns.tolist()
            support  = self.variance_selector.get_support()
            keep     = [c for c, s in zip(num_cols, support) if s]
            cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            df = df[keep + cat_cols]

        # 5. Drop correlated columns identified during fit
        if self._corr_drop_cols:
            drop = [c for c in self._corr_drop_cols if c in df.columns]
            df = df.drop(columns=drop)

        # 6. Apply fitted encoders
        df = self._encode(df, fit=False)

        # 7. Apply fitted scaler
        df = self._scale(df, fit=False)

        return df

    # =========================================================================
    # FIT HELPERS — each stores state and returns transformed data
    # =========================================================================

    def _fit_drop_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify and drop high-null columns using training data only."""
        null_frac = df.isnull().mean()
        self.dropped_columns_ = null_frac[null_frac > self.drop_missing_thresh].index.tolist()
        logger.info(
            "Dropping %d high-null columns (thresh=%.2f): %s",
            len(self.dropped_columns_), self.drop_missing_thresh, self.dropped_columns_,
        )
        return df.drop(columns=self.dropped_columns_)

    def _fit_impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit numeric and categorical imputers on training data."""
        df = df.copy()

        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            self.numeric_imputer = SimpleImputer(strategy=self.impute_strategy)
            df[num_cols] = self.numeric_imputer.fit_transform(df[num_cols])
            logger.info("Numeric imputer fitted (strategy=%s) on %d cols.", self.impute_strategy, len(num_cols))

        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            self.categorical_imputer = SimpleImputer(strategy="most_frequent")
            df[cat_cols] = self.categorical_imputer.fit_transform(df[cat_cols])
            logger.info("Categorical imputer fitted on %d cols.", len(cat_cols))

        return df

    def _fit_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and store outlier bounds from training data.
        Stores (lower, upper, train_median) per column — Bug 2 fix.
        """
        columns = df.select_dtypes(include=["number"]).columns.tolist()
        self.outlier_bounds_ = {}

        for col in columns:
            series = df[col].dropna()

            if self.outlier_strategy == "iqr":
                Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
            elif self.outlier_strategy == "zscore":
                mean, std = series.mean(), series.std()
                lower = mean - 3 * std
                upper = mean + 3 * std
            else:
                raise ValueError("outlier_strategy must be 'iqr' or 'zscore'.")

            # Bug 2 fix: store training median alongside bounds
            train_median = float(series.median())
            self.outlier_bounds_[col] = (lower, upper, train_median)

        logger.info("Outlier bounds fitted for %d columns.", len(self.outlier_bounds_))
        return df

    def _fit_variance_selector(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove zero (or low) variance numeric features."""
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if not num_cols:
            return df

        self.variance_selector = VarianceThreshold(threshold=self.variance_threshold)
        self.variance_selector.fit(df[num_cols])

        support  = self.variance_selector.get_support()
        removed  = [c for c, s in zip(num_cols, support) if not s]
        kept     = [c for c, s in zip(num_cols, support) if s]

        if removed:
            logger.info("VarianceThreshold removed %d cols: %s", len(removed), removed)

        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        return df[kept + cat_cols]

    def _fit_correlation_drop(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop one column from each pair with Pearson |r| ≥ threshold."""
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_cols) < 2:
            return df

        corr_matrix = df[num_cols].corr().abs()
        upper       = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        self._corr_drop_cols = [
            col for col in upper.columns
            if any(upper[col] >= self.correlation_threshold)
        ]

        if self._corr_drop_cols:
            logger.info(
                "Correlation drop (thresh=%.2f): removing %d cols: %s",
                self.correlation_threshold, len(self._corr_drop_cols), self._corr_drop_cols,
            )
            df = df.drop(columns=self._corr_drop_cols)

        return df

    # =========================================================================
    # APPLY HELPERS — used in both fit_transform and transform
    # =========================================================================

    def _apply_imputers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply previously fitted imputers to new data."""
        df = df.copy()

        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if self.numeric_imputer is not None and num_cols:
            df[num_cols] = self.numeric_imputer.transform(df[num_cols])

        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if self.categorical_imputer is not None and cat_cols:
            df[cat_cols] = self.categorical_imputer.transform(df[cat_cols])

        return df

    def _apply_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply stored outlier bounds.

        Bug 2 fix: impute method now uses the training-set median stored in
        outlier_bounds_, never the test-set median.
        """
        df = df.copy()

        for col, (lower, upper, train_median) in self.outlier_bounds_.items():
            if col not in df.columns:
                continue

            if self.outlier_method == "cap":
                df[col] = df[col].clip(lower, upper)

            elif self.outlier_method == "remove":
                df = df[(df[col] >= lower) & (df[col] <= upper)]

            elif self.outlier_method == "impute":
                # Bug 2 fix: use train_median, NOT df[col].median()
                mask = (df[col] < lower) | (df[col] > upper)
                df.loc[mask, col] = train_median

            else:
                raise ValueError("outlier_method must be 'cap', 'remove', or 'impute'.")

        return df

    def _encode(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Route to the appropriate encoder."""
        if self.encode_method == "none":
            return df
        if self.encode_method == "label":
            return self._encode_labels(df, fit=fit)
        if self.encode_method == "onehot":
            return self._encode_onehot(df, fit=fit)
        raise ValueError(f"Unsupported encode_method: {self.encode_method}")

    def _encode_onehot(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """One-hot encode categorical columns and align schema."""
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if not cat_cols:
            return df

        df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=self.drop_first, dtype=int)

        if fit:
            self._onehot_columns = df_enc.columns.tolist()

        return self._align_onehot(df_enc)

    def _align_onehot(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add missing columns (fill 0) and remove extra columns to match training schema."""
        if self._onehot_columns is None:
            return df

        for col in self._onehot_columns:
            if col not in df.columns:
                df[col] = 0

        extra = [c for c in df.columns if c not in self._onehot_columns]
        if extra:
            df = df.drop(columns=extra)

        return df[self._onehot_columns]

    def _encode_labels(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical columns."""
        df = df.copy()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col not in self.label_encoders:
                    continue
                le = self.label_encoders[col]
                df[col] = df[col].astype(str)
                # Handle unseen categories: map to first known class
                unseen = ~df[col].isin(set(le.classes_))
                if unseen.any():
                    df.loc[unseen, col] = le.classes_[0]
                df[col] = le.transform(df[col])

        return df

    def _scale(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Fit (or apply) the configured scaler on numeric columns."""
        if self.scaling_method is None:
            return df

        df = df.copy()
        columns = self.scale_columns or df.select_dtypes(include=["number"]).columns.tolist()
        existing = [c for c in columns if c in df.columns]

        if fit:
            scaler_map = {
                "standard":  StandardScaler,
                "minmax":    MinMaxScaler,
                "robust":    RobustScaler,
                "normalize": Normalizer,
            }
            if self.scaling_method not in scaler_map:
                raise ValueError(f"Unsupported scaling_method: {self.scaling_method}")

            self.scaler = scaler_map[self.scaling_method]()
            df[existing] = self.scaler.fit_transform(df[existing])
            logger.info("Scaler '%s' fitted on %d columns.", self.scaling_method, len(existing))
        else:
            if self.scaler is None:
                raise NotFittedError("Scaler has not been fitted.")
            df[existing] = self.scaler.transform(df[existing])

        return df

    # =========================================================================
    # DIAGNOSTICS (read-only helpers — do not modify state)
    # =========================================================================

    def missing_summary(self, df: pd.DataFrame) -> pd.Series:
        """Return non-zero missing-value counts."""
        missing = df.isnull().sum()
        return missing[missing > 0]

    def detect_outliers_iqr(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Return a boolean mask of IQR outliers.

        Reuses fitted bounds if available (avoids duplicate computation).
        """
        cols = cols or df.select_dtypes(include=np.number).columns.tolist()
        mask = pd.DataFrame(False, index=df.index, columns=cols)

        for col in cols:
            if col in self.outlier_bounds_:
                lower, upper, _ = self.outlier_bounds_[col]
            else:
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

            mask[col] = (df[col] < lower) | (df[col] > upper)

        counts = mask.sum()
        logger.info("IQR Outliers:\n%s", counts[counts > 0].to_string())
        return mask

    def detect_outliers_zscore(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Return a boolean mask of z-score outliers."""
        cols = cols or df.select_dtypes(include=np.number).columns.tolist()
        zscores = (df[cols] - df[cols].mean()) / df[cols].std()
        mask = zscores.abs() > threshold
        counts = mask.sum()
        logger.info("Z-score Outliers:\n%s", counts[counts > 0].to_string())
        return mask

    def encode_cyclical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode 'month' and 'day' columns as sin/cos pairs."""
        df = df.copy()

        if "month" in df.columns:
            df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
            df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
            df = df.drop(columns=["month"])

        if "day" in df.columns:
            df["day_sin"] = np.sin(2 * np.pi * df["day"] / 31.0)
            df["day_cos"] = np.cos(2 * np.pi * df["day"] / 31.0)
            df = df.drop(columns=["day"])

        return df
