
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer,
    LabelEncoder
)


class Preprocessor:

    """
    Complete preprocessing utility class.

    Features:
    - Missing value handling
    - Outlier handling
    - Feature scaling
    - Categorical encoding
    """

    def __init__(self):

        self.scaler = None

        self.numeric_imputer = None
        self.categorical_imputer = None

        self.label_encoders = {}

        self._num_fill = {}
        self._cat_fill = {}

    # =========================================================
    # DATAFRAME INFO
    # =========================================================

    def dataframe_info(self, df: pd.DataFrame):

        df.info()

    # =========================================================
    # MISSING VALUES
    # =========================================================

    def missing_values(self, df: pd.DataFrame):

        missing = df.isnull().sum()

        print(missing)

        return missing[missing > 0]

    def impute_numeric(
        self,
        df: pd.DataFrame,
        strategy: str = "mean"
    ):

        """
        Impute numerical columns.

        Strategies:
        - mean
        - median
        """

        df = df.copy()

        num_cols = df.select_dtypes(
            include=["number"]
        ).columns

        self.numeric_imputer = SimpleImputer(
            strategy=strategy
        )

        df[num_cols] = self.numeric_imputer.fit_transform(
            df[num_cols]
        )

        # Store fill values
        for idx, col in enumerate(num_cols):

            self._num_fill[col] = (
                self.numeric_imputer.statistics_[idx]
            )

        return df

    def impute_categorical(
        self,
        df: pd.DataFrame,
        strategy: str = "most_frequent"
    ):

        df = df.copy()

        cat_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns

        self.categorical_imputer = SimpleImputer(
            strategy=strategy
        )

        df[cat_cols] = self.categorical_imputer.fit_transform(
            df[cat_cols]
        )

        # Store fill values
        for idx, col in enumerate(cat_cols):

            self._cat_fill[col] = (
                self.categorical_imputer.statistics_[idx]
            )

        return df

    def fill_missing(
        self,
        df: pd.DataFrame,
        strategy: str = "median"
    ):

        """
        Wrapper method for complete missing value handling.
        """

        df = self.impute_numeric(
            df,
            strategy=strategy
        )

        df = self.impute_categorical(
            df,
            strategy="most_frequent"
        )

        print(
            f"[Preprocessor] Missing values handled."
        )

        return df

    def drop_missing(
        self,
        df: pd.DataFrame,
        thresh: float = 0.5
    ):

        """
        Drop columns with high missing ratio.
        """

        null_frac = df.isnull().mean()

        drop_cols = null_frac[
            null_frac > thresh
        ].index.tolist()

        print(
            f"[Preprocessor] Dropping "
            f"{len(drop_cols)} high-null cols."
        )

        return df.drop(columns=drop_cols)

    # =========================================================
    # FEATURE SCALING
    # =========================================================

    def scale_features(
        self,
        X: pd.DataFrame,
        columns: list = None,
        method: str = "standard"
    ):

        X = X.copy()

        if columns is None:

            columns = X.select_dtypes(
                include=['number']
            ).columns

        if method == "standard":

            self.scaler = StandardScaler()

        elif method == "minmax":

            self.scaler = MinMaxScaler()

        elif method == "robust":

            self.scaler = RobustScaler()

        elif method == "normalize":

            self.scaler = Normalizer()

        else:

            raise ValueError(
                f"Unsupported scaling method: {method}"
            )

        X[columns] = self.scaler.fit_transform(
            X[columns]
        )

        print(
            f"[Preprocessor] Scaled "
            f"{len(columns)} columns "
            f"using '{method}'."
        )

        return X

    # =========================================================
    # ENCODING
    # =========================================================

    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: list = None,
        drop_first: bool = False
    ):

        """
        One-hot encode categorical features.
        """

        df = df.copy()

        if columns is None:

            columns = df.select_dtypes(
                include=['object', 'category']
            ).columns

        df = pd.get_dummies(
            df,
            columns=columns,
            drop_first=drop_first,
            dtype=int
        )

        return df

    def encode_labels(
        self,
        df: pd.DataFrame
    ):

        """
        Label encode categorical columns.
        """

        df = df.copy()

        for col in df.select_dtypes(
            exclude=np.number
        ).columns:

            le = LabelEncoder()

            df[col] = le.fit_transform(
                df[col].astype(str)
            )

            self.label_encoders[col] = le

        return df

    # =========================================================
    # OUTLIER HANDLING
    # =========================================================

    def detect_outliers_iqr(
        self,
        df: pd.DataFrame,
        cols: list = None
    ):

        """
        Detect outliers using IQR.
        """

        cols = cols or df.select_dtypes(
            include=np.number
        ).columns.tolist()

        mask = pd.DataFrame(
            False,
            index=df.index,
            columns=cols
        )

        for col in cols:

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)

            IQR = Q3 - Q1

            mask[col] = (
                (df[col] < Q1 - 1.5 * IQR)
                |
                (df[col] > Q3 + 1.5 * IQR)
            )

        counts = mask.sum()

        print(
            f"[Preprocessor] IQR Outliers:\n"
            f"{counts[counts > 0]}"
        )

        return mask

    def detect_outliers_zscore(
        self,
        df: pd.DataFrame,
        cols: list = None,
        threshold: float = 3.0
    ):

        """
        Detect outliers using Z-score.
        """

        cols = cols or df.select_dtypes(
            include=np.number
        ).columns.tolist()

        zscores = (
            (df[cols] - df[cols].mean())
            /
            df[cols].std()
        )

        mask = zscores.abs() > threshold

        counts = mask.sum()

        print(
            f"[Preprocessor] "
            f"Z-score Outliers:\n"
            f"{counts[counts > 0]}"
        )

        return mask

    def handle_outliers(
        self,
        df: pd.DataFrame,
        columns: list = None,
        method: str = "cap",
        strategy: str = "iqr"
    ):

        """
        Handles outliers using multiple strategies.

        Methods:
        - cap
        - remove
        - impute

        Strategies:
        - iqr
        - zscore
        """

        df = df.copy()

        if columns is None:

            columns = df.select_dtypes(
                include=['number']
            ).columns

        for col in columns:

            if strategy == 'iqr':

                Q1, Q3 = df[col].quantile(
                    [0.25, 0.75]
                )

                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

            elif strategy == 'zscore':

                mean = df[col].mean()
                std = df[col].std()

                lower = mean - 3 * std
                upper = mean + 3 * std

            else:

                raise ValueError(
                    "Strategy must be "
                    "'iqr' or 'zscore'"
                )

            # Apply Method

            if method == 'cap':

                df[col] = df[col].clip(
                    lower,
                    upper
                )

            elif method == 'remove':

                df = df[
                    (df[col] >= lower)
                    &
                    (df[col] <= upper)
                ]

            elif method == 'impute':

                median = df[col].median()

                df.loc[
                    (df[col] < lower)
                    |
                    (df[col] > upper),
                    col
                ] = median

            else:

                raise ValueError(
                    "Method must be "
                    "'cap', 'remove', or 'impute'"
                )

        return df