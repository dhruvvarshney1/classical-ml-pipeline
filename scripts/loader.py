from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """
    Load, inspect, split, and target-transform tabular datasets.

    Attributes
    ----------
    target_transform_ : str | None
        The transform that was applied to y (e.g. "log").  None if no
        transform was applied.  Used by inverse_transform_target().
    """

    def __init__(self) -> None:
        self.target_transform_: str | None = None

    # =========================================================================
    # LOAD / SAVE
    # =========================================================================

    @staticmethod
    def load_data(
        path: str | Path,
        read_options: dict | None = None,
    ) -> pd.DataFrame:
        """
        Load a CSV, Excel, JSON, or Parquet file into a DataFrame.

        Parameters
        ----------
        path : str | Path
        read_options : dict, optional
            Passed to the underlying pandas reader.  Can be a flat dict
            (applied to all formats) or a nested dict keyed by
            "csv" / "excel" / "json" / "parquet".

        Returns
        -------
        pd.DataFrame
        """
        file_ext = Path(path).suffix.lower()
        read_options = read_options or {}

        def _options_for(ext_key: str) -> dict:
            if any(k in read_options for k in ("csv", "excel", "json", "parquet")):
                return read_options.get(ext_key, {})
            return read_options

        readers = {
            ".csv":     lambda: pd.read_csv(path, **_options_for("csv")),
            ".xlsx":    lambda: pd.read_excel(path, **_options_for("excel")),
            ".json":    lambda: pd.read_json(path, **_options_for("json")),
            ".parquet": lambda: pd.read_parquet(path, **_options_for("parquet")),
        }

        if file_ext not in readers:
            raise ValueError(f"Unsupported file type: {file_ext}")

        df = readers[file_ext]()
        logger.info("Loaded %s — shape %s", path, df.shape)
        return df

    @staticmethod
    def eda_summary(df: pd.DataFrame) -> None:
        """
        Log a structured EDA summary of the raw dataset.

        Satisfies Step 1 (shape / dtype checkpoint) and Step 2 (summary
        statistics) of the classical ML workflow.  Called before any
        train/test split so statistics reflect the full dataset.

        Parameters
        ----------
        df : pd.DataFrame — raw feature matrix (may still include target)
        """
        sep = "=" * 60

        # --- Shape & dtypes ---
        logger.info(sep)
        logger.info("EDA SUMMARY")
        logger.info(sep)
        logger.info("Shape      : %d rows × %d columns", *df.shape)
        logger.info("Dtypes:\n%s", df.dtypes.to_string())

        # --- Missing values ---
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            logger.info("Missing values : None")
        else:
            missing_pct = (missing / len(df) * 100).round(2)
            missing_df = pd.DataFrame({"Count": missing, "Pct (%)": missing_pct})
            logger.info("Missing values:\n%s", missing_df.to_string())

        # --- Summary statistics (numeric) ---
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            logger.info("Numeric summary (mean / std / skew):")
            desc = df[num_cols].agg(["mean", "median", "std", "min", "max"])
            skew = df[num_cols].skew().rename("skew")
            full = pd.concat([desc, skew.to_frame().T]).round(4)
            logger.info("\n%s", full.to_string())

        # --- Categorical columns ---
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            logger.info("Categorical columns (%d): %s", len(cat_cols), cat_cols)
            for col in cat_cols[:10]:   # limit to first 10 to avoid log spam
                vc = df[col].value_counts()
                logger.info(
                    "  %s — %d unique values. Top 5:\n%s",
                    col, df[col].nunique(), vc.head(5).to_string(),
                )

        logger.info(sep)



    @staticmethod
    def save_data(df: pd.DataFrame, path: str | Path) -> None:
        """
        Save a DataFrame to CSV, Excel, JSON, or Parquet.

        Parameters
        ----------
        df : pd.DataFrame
        path : str | Path
        """
        file_ext = Path(path).suffix.lower()

        writers = {
            ".csv":     lambda: df.to_csv(path, index=False),
            ".xlsx":    lambda: df.to_excel(path, index=False),
            ".json":    lambda: df.to_json(path, orient="records", indent=2),
            ".parquet": lambda: df.to_parquet(path, index=False),
        }

        if file_ext not in writers:
            raise ValueError(f"Unsupported file type: {file_ext}")

        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            writers[file_ext]()
            logger.info(
                "Saved -> %s  (%d rows, %d cols)",
                path, df.shape[0], df.shape[1],
            )
        except Exception as exc:
            raise IOError(f"Failed to save data to {path}: {exc}") from exc

    # =========================================================================
    # SPLITS
    # =========================================================================

    def feature_target_split(
        self,
        df: pd.DataFrame,
        target: str | None = None,
        transform: str | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Separate feature matrix X from target vector y.

        Parameters
        ----------
        df : pd.DataFrame
        target : str, optional
            Target column name.  Defaults to ``CFG.data.target_column``.
        transform : str | None
            "log" applies np.log1p to y.  The transform is stored in
            ``self.target_transform_`` so predictions can be inverted.

        Returns
        -------
        X : pd.DataFrame
        y : pd.Series
        """
        target = target or CFG.data.target_column
        transform = transform or CFG.data.target_transform

        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in DataFrame.")

        X = df.drop(columns=[target])
        y = df[target].copy()

        if transform == "log":
            if (y < 0).any():
                raise ValueError(
                    "Log transform cannot be applied to negative target values."
                )
            y = np.log1p(y)
            self.target_transform_ = "log"
            logger.info("Applied log1p transform to target '%s'.", target)
        else:
            self.target_transform_ = None

        return X, y

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        """
        Reverse any transform that was applied to y during feature_target_split.

        Call this on model predictions before evaluation when a transform
        was applied to the target.

        Parameters
        ----------
        y : array-like

        Returns
        -------
        np.ndarray — values in the original target scale
        """
        y = np.asarray(y)
        if self.target_transform_ == "log":
            return np.expm1(y)
        return y

    # =========================================================================
    # COLUMN UTILITIES
    # =========================================================================

    @staticmethod
    def num_cat_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (numeric_df, categorical_df)."""
        num = df.select_dtypes(include=["number"])
        cat = df.select_dtypes(include=["object", "category"])
        return num, cat

    @staticmethod
    def get_num_cat_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Return (numeric_column_names, categorical_column_names)."""
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        return num_cols, cat_cols

    # =========================================================================
    # TRAIN / TEST SPLIT
    # =========================================================================

    @staticmethod
    def train_test_split_data(
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float | None = None,
        random_state: int | None = None,
        shuffle: bool | None = None,
        stratify=None,
    ):
        """
        Wrapper around sklearn train_test_split with config defaults.

        Parameters
        ----------
        X, y : features and target
        test_size : float, optional — defaults to CFG.split.test_size
        random_state : int, optional — defaults to CFG.split.random_state
        shuffle : bool, optional — defaults to CFG.split.shuffle
        stratify : array-like, optional

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        test_size    = test_size    if test_size    is not None else CFG.split.test_size
        random_state = random_state if random_state is not None else CFG.split.random_state
        shuffle      = shuffle      if shuffle      is not None else CFG.split.shuffle

        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle,
            stratify=stratify,
        )
