from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

try:
    import plotly.express as px
    PLOTLY = True
except ImportError:
    PLOTLY = False

from config import CFG
from logger import get_logger

logger = get_logger(__name__)


class Visualizer:
    """
    Lightweight, config-driven visualization toolkit.

    Parameters
    ----------
    save : bool — save figures to disk
    figures_dir : Path | str — output directory (defaults to CFG.viz.figures_dir)
    style : str — seaborn style
    figsize : tuple — default figure size
    dpi : int — resolution
    """

    def __init__(
        self,
        save: bool | None = None,
        figures_dir: Path | str | None = None,
        style: str | None = None,
        figsize: tuple | None = None,
        dpi: int | None = None,
    ) -> None:
        cfg = CFG.viz

        self.save        = save        if save        is not None else cfg.save
        self.figures_dir = Path(figures_dir) if figures_dir else cfg.figures_dir
        self.figsize     = figsize     or cfg.figsize
        self.dpi         = dpi        or cfg.dpi

        sns.set_style(style or cfg.style)
        plt.rcParams.update({"figure.dpi": self.dpi})

    # =========================================================================
    # INTERNAL SAVE
    # =========================================================================

    def _save(self, name: str) -> None:
        if not self.save:
            return
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        path = self.figures_dir / f"{name}.png"
        plt.savefig(path, bbox_inches="tight")
        logger.info("Figure saved -> %s", path)

    # =========================================================================
    # DISTRIBUTIONS
    # =========================================================================

    def histplot(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
        bins: int = 30,
    ) -> None:
        """Plot histograms (with KDE) for numeric columns."""
        cols = list(cols or df.select_dtypes(include=np.number).columns[:4])
        n    = len(cols)

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        axes = [axes] if n == 1 else list(axes)

        for ax, col in zip(axes, cols):
            sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
            ax.set_title(col)

        plt.tight_layout()
        self._save("histplot")
        plt.show()

    def boxplot(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
    ) -> None:
        """Box plots for numeric columns."""
        cols = list(cols or df.select_dtypes(include=np.number).columns[:8])
        plt.figure(figsize=self.figsize)
        df[cols].boxplot()
        plt.xticks(rotation=45)
        plt.title("Box Plot")
        plt.tight_layout()
        self._save("boxplot")
        plt.show()

    # =========================================================================
    # RELATIONSHIPS
    # =========================================================================

    def scatterplot(
        self,
        df: pd.DataFrame,
        x: str,
        y: str,
        hue: str | None = None,
    ) -> None:
        """Scatter plot of two columns."""
        plt.figure(figsize=self.figsize)
        sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.7)
        plt.title(f"{x} vs {y}")
        self._save(f"scatter_{x}_{y}")
        plt.show()

    def pairplot(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
        hue: str | None = None,
    ) -> None:
        """Pair plot for up to 5 numeric columns."""
        cols = list(cols or df.select_dtypes(include=np.number).columns[:5])
        subset = cols + ([hue] if hue else [])
        sns.pairplot(df[subset], hue=hue, diag_kind="kde")
        self._save("pairplot")
        plt.show()

    def heatmap(self, corr: pd.DataFrame) -> None:
        """Correlation heatmap."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Correlation Matrix")
        plt.tight_layout()
        self._save("heatmap")
        plt.show()

    def target_correlation(
        self,
        X,
        y,
        top_n: int = 10,
    ) -> None:
        """Bar chart of the top-N features most correlated with the target."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        corr = (
            X.corrwith(pd.Series(y))
            .sort_values(key=np.abs, ascending=False)
            .head(top_n)
        )

        plt.figure(figsize=self.figsize)
        corr.sort_values().plot(kind="barh")
        plt.title(f"Top {top_n} Features Correlated with Target")
        plt.tight_layout()
        self._save("target_correlation")
        plt.show()

    # =========================================================================
    # REGRESSION DIAGNOSTICS
    # =========================================================================

    def residual_plot(self, y_true, y_pred) -> None:
        """Residuals-vs-fitted and residual distribution plots."""
        residuals = np.asarray(y_true) - np.asarray(y_pred)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].scatter(y_pred, residuals, alpha=0.6)
        axes[0].axhline(0, color="red", linestyle="--")
        axes[0].set_xlabel("Fitted")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Fitted")

        axes[1].hist(residuals, bins=30)
        axes[1].set_title("Residual Distribution")

        plt.tight_layout()
        self._save("residuals")
        plt.show()

    def qq_plot(self, residuals) -> None:
        """Normal Q-Q plot of residuals."""
        plt.figure(figsize=(6, 6))
        stats.probplot(residuals, dist="norm", plot=plt)
        plt.title("Q-Q Plot")
        self._save("qq_plot")
        plt.show()

    def actual_vs_predicted(self, y_true, y_pred) -> None:
        """Scatter plot of actual vs. predicted values with identity line."""
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.7)

        lo = min(np.min(y_true), np.min(y_pred))
        hi = max(np.max(y_true), np.max(y_pred))
        plt.plot([lo, hi], [lo, hi], linestyle="--", color="red")

        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Actual vs Predicted")
        self._save("actual_vs_predicted")
        plt.show()

    # =========================================================================
    # FEATURE IMPORTANCE
    # =========================================================================

    def feature_importance(
        self,
        feature_names,
        importances,
        top_n: int = 15,
    ) -> None:
        """Horizontal bar chart of feature importances."""
        df = (
            pd.DataFrame({"Feature": feature_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(top_n)
        )

        plt.figure(figsize=self.figsize)
        plt.barh(df["Feature"], df["Importance"])
        plt.gca().invert_yaxis()
        plt.title("Feature Importance")
        plt.tight_layout()
        self._save("feature_importance")
        plt.show()

    # =========================================================================
    # CLASSIFICATION
    # =========================================================================

    def confusion_matrix_plot(self, cm, labels=None) -> None:
        """Annotated confusion matrix heatmap."""
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels,
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        self._save("confusion_matrix")
        plt.show()

    def roc_curve_plot(self, fpr, tpr, auc_score: float) -> None:
        """ROC curve with AUC annotation."""
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        self._save("roc_curve")
        plt.show()

    # =========================================================================
    # PLOTLY (optional)
    # =========================================================================

    def plotly_scatter(
        self,
        df: pd.DataFrame,
        x: str,
        y: str,
        color: str | None = None,
    ) -> None:
        """Interactive scatter plot via Plotly (requires plotly installed)."""
        if not PLOTLY:
            logger.warning("Plotly not installed.  Install with: pip install plotly")
            return

        fig = px.scatter(df, x=x, y=y, color=color, template="plotly_white")
        fig.show()
