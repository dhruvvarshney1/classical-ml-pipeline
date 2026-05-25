"""visualization.py – Minimal visualization utilities."""

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

# Optional Plotly
try:
    import plotly.express as px
    PLOTLY = True
except ImportError:
    PLOTLY = False


FIGURES_DIR = "reports/figures"


class Visualizer:

    """
    Lightweight visualization toolkit.

    Features:
    - EDA plots
    - Correlation analysis
    - Regression diagnostics
    - Feature importance
    - Classification plots
    - Optional Plotly support
    """

    def __init__(
        self,
        save: bool = True,
        style: str = "whitegrid",
        figsize: tuple = (10, 6)
    ):

        self.save = save
        self.figsize = figsize

        sns.set_style(style)

        plt.rcParams.update({
            "figure.dpi": 100
        })

    # =========================================================
    # SAVE FIGURE
    # =========================================================

    def _save(self, name: str):

        if self.save:

            os.makedirs(
                FIGURES_DIR,
                exist_ok=True
            )

            plt.savefig(
                f"{FIGURES_DIR}/{name}.png",
                bbox_inches="tight"
            )

            print(
                f"[Visualizer] Saved -> "
                f"{FIGURES_DIR}/{name}.png"
            )

    # =========================================================
    # DISTRIBUTIONS
    # =========================================================

    def histplot(
        self,
        df: pd.DataFrame,
        cols: list = None,
        bins: int = 30
    ):

        cols = cols or df.select_dtypes(
            include=np.number
        ).columns[:4]

        n = len(cols)

        fig, axes = plt.subplots(
            1,
            n,
            figsize=(5 * n, 4)
        )

        axes = [axes] if n == 1 else axes

        for ax, col in zip(axes, cols):

            sns.histplot(
                df[col].dropna(),
                bins=bins,
                kde=True,
                ax=ax
            )

            ax.set_title(col)

        plt.tight_layout()

        self._save("histplot")

        plt.show()

    def boxplot(
        self,
        df: pd.DataFrame,
        cols: list = None
    ):

        cols = cols or df.select_dtypes(
            include=np.number
        ).columns[:8]

        plt.figure(figsize=self.figsize)

        df[cols].boxplot()

        plt.xticks(rotation=45)

        plt.title("Box Plot")

        plt.tight_layout()

        self._save("boxplot")

        plt.show()

    # =========================================================
    # RELATIONSHIPS
    # =========================================================

    def scatterplot(
        self,
        df: pd.DataFrame,
        x: str,
        y: str,
        hue: str = None
    ):

        plt.figure(figsize=self.figsize)

        sns.scatterplot(
            data=df,
            x=x,
            y=y,
            hue=hue,
            alpha=0.7
        )

        plt.title(f"{x} vs {y}")

        self._save(f"scatter_{x}_{y}")

        plt.show()

    def pairplot(
        self,
        df: pd.DataFrame,
        cols: list = None,
        hue: str = None
    ):

        cols = cols or df.select_dtypes(
            include=np.number
        ).columns[:5].tolist()

        sns.pairplot(
            df[cols + ([hue] if hue else [])],
            hue=hue,
            diag_kind="kde"
        )

        self._save("pairplot")

        plt.show()

    def heatmap(
        self,
        corr: pd.DataFrame
    ):

        plt.figure(figsize=(10, 8))

        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0
        )

        plt.title("Correlation Matrix")

        plt.tight_layout()

        self._save("heatmap")

        plt.show()

    def target_correlation(
        self,
        X,
        y,
        top_n: int = 10
    ):

        if not isinstance(X, pd.DataFrame):

            X = pd.DataFrame(X)

        corr = X.corrwith(
            pd.Series(y)
        ).sort_values(
            key=np.abs,
            ascending=False
        ).head(top_n)

        plt.figure(figsize=self.figsize)

        corr.sort_values().plot(
            kind="barh"
        )

        plt.title(
            f"Top {top_n} Correlated Features"
        )

        plt.tight_layout()

        self._save("target_correlation")

        plt.show()

    # =========================================================
    # REGRESSION DIAGNOSTICS
    # =========================================================

    def residual_plot(
        self,
        y_true,
        y_pred
    ):

        residuals = np.array(y_true) - np.array(y_pred)

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12, 4)
        )

        # Residuals vs Fitted

        axes[0].scatter(
            y_pred,
            residuals,
            alpha=0.6
        )

        axes[0].axhline(
            0,
            color="red",
            linestyle="--"
        )

        axes[0].set_title(
            "Residuals vs Fitted"
        )

        # Residual Distribution

        axes[1].hist(
            residuals,
            bins=30
        )

        axes[1].set_title(
            "Residual Distribution"
        )

        plt.tight_layout()

        self._save("residuals")

        plt.show()

    def qq_plot(
        self,
        residuals
    ):

        plt.figure(figsize=(6, 6))

        stats.probplot(
            residuals,
            dist="norm",
            plot=plt
        )

        plt.title("Q-Q Plot")

        self._save("qq_plot")

        plt.show()

    def actual_vs_predicted(
        self,
        y_true,
        y_pred
    ):

        plt.figure(figsize=(6, 6))

        plt.scatter(
            y_true,
            y_pred,
            alpha=0.7
        )

        min_val = min(
            np.min(y_true),
            np.min(y_pred)
        )

        max_val = max(
            np.max(y_true),
            np.max(y_pred)
        )

        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            linestyle="--"
        )

        plt.xlabel("Actual")

        plt.ylabel("Predicted")

        plt.title("Actual vs Predicted")

        self._save("actual_vs_predicted")

        plt.show()

    # =========================================================
    # FEATURE IMPORTANCE
    # =========================================================

    def feature_importance(
        self,
        feature_names,
        importances,
        top_n: int = 15
    ):

        importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importances

        }).sort_values(
            "Importance",
            ascending=False
        ).head(top_n)

        plt.figure(figsize=self.figsize)

        plt.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        plt.gca().invert_yaxis()

        plt.title(
            "Feature Importance"
        )

        plt.tight_layout()

        self._save("feature_importance")

        plt.show()

    # =========================================================
    # CLASSIFICATION
    # =========================================================

    def confusion_matrix_plot(
        self,
        cm,
        labels=None
    ):

        plt.figure(figsize=(5, 4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )

        plt.xlabel("Predicted")

        plt.ylabel("Actual")

        plt.title("Confusion Matrix")

        self._save("confusion_matrix")

        plt.show()

    def roc_curve_plot(
        self,
        fpr,
        tpr,
        auc_score
    ):

        plt.figure(figsize=(6, 5))

        plt.plot(
            fpr,
            tpr,
            label=f"AUC = {auc_score:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        plt.xlabel(
            "False Positive Rate"
        )

        plt.ylabel(
            "True Positive Rate"
        )

        plt.title(
            "ROC Curve"
        )

        plt.legend()

        self._save("roc_curve")

        plt.show()

    # =========================================================
    # PLOTLY
    # =========================================================

    def plotly_scatter(
        self,
        df: pd.DataFrame,
        x: str,
        y: str,
        color: str = None
    ):

        if not PLOTLY:

            print(
                "[Visualizer] "
                "Plotly not installed."
            )

            return

        fig = px.scatter(
            df,
            x=x,
            y=y,
            color=color,
            template="plotly_white"
        )

        fig.show()