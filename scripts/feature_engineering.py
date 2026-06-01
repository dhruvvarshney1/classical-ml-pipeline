"""
feature_engineering.py — Step 7: Feature Selection & Transformation

Implements skew correction (log1p / Box-Cox / Yeo-Johnson) and redundant
feature removal.  This class is used internally by ``Preprocessor``; it is
not called directly from main.py.

Workflow (leakage-safe)
-----------------------
1. Call ``fit_transform(X_train)`` on training data only.
2. Call ``transform(X_test)``   on test / validation data.

The skew statistics and PowerTransformer parameters are learned from
X_train and stored as state, then applied unchanged to X_test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer
from sklearn.exceptions import NotFittedError

from logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Leakage-safe skew correction and redundant feature removal.

    Parameters
    ----------
    skew_threshold : float | None
        Columns with ``|skew| >= skew_threshold`` will be transformed.
        Set to ``None`` to disable skew correction.
    skew_transform : str
        One of ``"log1p"``, ``"boxcox"``, or ``"yeo-johnson"``.
        - ``"log1p"``      — ``np.log1p(x)``. Safe for x >= 0. Fast, interpretable.
        - ``"boxcox"``     — Box-Cox via ``PowerTransformer``. Requires x > 0.
        - ``"yeo-johnson"``— Yeo-Johnson via ``PowerTransformer``. Works for any sign.
    """

    def __init__(
        self,
        skew_threshold: float | None = 1.0,
        skew_transform: str = "log1p",
    ) -> None:
        self.skew_threshold = skew_threshold
        self.skew_transform = skew_transform

        # ---- Learned state ----
        self._skewed_cols: list[str] = []          # columns that were transformed
        self._pt: PowerTransformer | None = None   # fitted only for boxcox / yeo-johnson
        self._log1p_cols: list[str] = []           # columns transformed with log1p
        self.is_fitted_: bool = False

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify skewed columns, fit the transformer, and return transformed data.

        Parameters
        ----------
        df : pd.DataFrame — numeric feature matrix (should already be imputed)

        Returns
        -------
        pd.DataFrame — with skewed columns corrected
        """
        if self.skew_threshold is None:
            self.is_fitted_ = True
            return df

        df = df.copy()
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()

        # Identify skewed columns from training data
        skew_series = df[num_cols].skew().abs()
        self._skewed_cols = skew_series[skew_series >= self.skew_threshold].index.tolist()

        if not self._skewed_cols:
            logger.info("No columns exceed skew threshold (%.2f). Skew correction skipped.", self.skew_threshold)
            self.is_fitted_ = True
            return df

        logger.info(
            "Skew correction (%s) applied to %d columns: %s",
            self.skew_transform, len(self._skewed_cols), self._skewed_cols,
        )

        if self.skew_transform == "log1p":
            df = self._fit_transform_log1p(df)

        elif self.skew_transform in ("boxcox", "yeo-johnson"):
            method = "box-cox" if self.skew_transform == "boxcox" else "yeo-johnson"
            self._pt = PowerTransformer(method=method, standardize=False)
            df[self._skewed_cols] = self._pt.fit_transform(df[self._skewed_cols])

        else:
            raise ValueError(
                f"skew_transform must be 'log1p', 'boxcox', or 'yeo-johnson'. Got: {self.skew_transform!r}"
            )

        self.is_fitted_ = True
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted skew transforms to new data (test / inference).

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        if not self.is_fitted_:
            raise NotFittedError("Call fit_transform() on training data before transform().")

        if not self._skewed_cols:
            return df

        df = df.copy()

        if self.skew_transform == "log1p":
            # Apply log1p only to columns present in the test set
            cols_present = [c for c in self._log1p_cols if c in df.columns]
            if cols_present:
                df[cols_present] = np.log1p(df[cols_present].clip(lower=0))

        elif self.skew_transform in ("boxcox", "yeo-johnson"):
            if self._pt is None:
                raise NotFittedError("PowerTransformer not fitted.")
            cols_present = [c for c in self._skewed_cols if c in df.columns]
            if cols_present:
                df[cols_present] = self._pt.transform(df[cols_present])

        return df

    # =========================================================================
    # REDUNDANT FEATURE REMOVAL
    # =========================================================================

    @staticmethod
    def drop_redundant(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """
        Drop a specified list of redundant columns.

        Parameters
        ----------
        df : pd.DataFrame
        cols : list[str] — column names to remove (missing columns are ignored)

        Returns
        -------
        pd.DataFrame
        """
        to_drop = [c for c in cols if c in df.columns]
        if to_drop:
            logger.info("Dropping %d redundant columns: %s", len(to_drop), to_drop)
            df = df.drop(columns=to_drop)
        return df

    # =========================================================================
    # DIAGNOSTICS
    # =========================================================================

    def skew_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame showing the skew of all numeric columns.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame — columns: [feature, skew, |skew|, will_transform]
        """
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        skews = df[num_cols].skew()
        report = pd.DataFrame({
            "feature":        skews.index,
            "skew":           skews.values,
            "|skew|":         skews.abs().values,
            "will_transform": (
                skews.abs() >= self.skew_threshold
                if self.skew_threshold is not None
                else [False] * len(skews)
            ),
        }).sort_values("|skew|", ascending=False).reset_index(drop=True)
        return report

    # =========================================================================
    # PRIVATE HELPERS
    # =========================================================================

    def _fit_transform_log1p(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply log1p to skewed columns.

        Non-negative columns are transformed directly.
        Columns with negative values fall back to Yeo-Johnson so the
        pipeline never crashes on arbitrary data.
        """
        self._log1p_cols = []
        yj_cols = []

        for col in self._skewed_cols:
            if col not in df.columns:
                continue
            if df[col].min() >= 0:
                self._log1p_cols.append(col)
            else:
                logger.warning(
                    "Column '%s' has negative values — falling back to Yeo-Johnson for log1p.", col
                )
                yj_cols.append(col)

        if self._log1p_cols:
            df[self._log1p_cols] = np.log1p(df[self._log1p_cols])

        if yj_cols:
            pt = PowerTransformer(method="yeo-johnson", standardize=False)
            df[yj_cols] = pt.fit_transform(df[yj_cols])
            # Store fallback transformer for transform()
            if self._pt is None:
                self._pt = pt
                self._skewed_cols = list(set(self._skewed_cols) - set(self._log1p_cols))

        return df
