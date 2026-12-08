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
        self.interactive = cfg.interactive

        sns.set_style(style or cfg.style)
        plt.rcParams.update({"figure.dpi": self.dpi})


    # =========================================================================
    # INTERNAL SAVE / SHOW
    # =========================================================================

    def _save(self, name: str) -> None:
        if not self.save:
            return
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        path = self.figures_dir / f"{name}.png"
        plt.savefig(path, bbox_inches="tight")
        logger.info("Figure saved -> %s", path)

    def _show(self) -> None:
        """
        Display the current figure only when running interactively.

        In non-interactive (terminal / script) mode, the figure is saved to
        disk and closed immediately so the pipeline never blocks on a GUI
        window. Set ``CFG.viz.interactive = True`` to re-enable pop-up plots.
        """
        if self.interactive:
            plt.show()
        else:
            plt.close("all")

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
        self._show()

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
        self._show()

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
        self._show()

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
        self._show()

    def heatmap(self, corr: pd.DataFrame, max_annot: int = 30) -> None:
        """
        Correlation heatmap.

        Annotations are disabled when the matrix exceeds ``max_annot``
        features to avoid hanging matplotlib on high-dimensional data.
        """
        n = corr.shape[0]
        annot = n <= max_annot
        size  = max(8, min(n * 0.5, 20))
        plt.figure(figsize=(size, size * 0.8))
        sns.heatmap(
            corr, annot=annot,
            fmt=".2f" if annot else "",
            cmap="coolwarm", center=0,
        )
        plt.title(f"Correlation Matrix ({n} features)")
        plt.tight_layout()
        self._save("heatmap")
        self._show()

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
        self._show()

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
        self._show()

    def qq_plot(self, residuals) -> None:
        """Normal Q-Q plot of residuals."""
        plt.figure(figsize=(6, 6))
        stats.probplot(residuals, dist="norm", plot=plt)
        plt.title("Q-Q Plot")
        self._save("qq_plot")
        self._show()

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
        self._show()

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
        importances = np.asarray(importances).ravel()
        feature_names = list(feature_names)
        if len(feature_names) != len(importances):
            if len(feature_names) > len(importances):
                feature_names = feature_names[: len(importances)]
            else:
                feature_names = feature_names + [f"f{i}" for i in range(len(feature_names), len(importances))]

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
        self._show()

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
        self._show()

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
        self._show()

    def roc_auc_plot(self, y_true, y_score, classes=None) -> None:
        """
        Plot ROC curve(s) with AUC annotation.

        Handles binary (single curve) and multi-class (one curve per class,
        One-vs-Rest) classification automatically.

        Parameters
        ----------
        y_true : array-like — true class labels
        y_score : array-like — probability scores or decision function output.
                  For binary: shape (n,) or (n, 2). For multi-class: (n, k).
        classes : list, optional — class labels (auto-detected if None)
        """
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize

        y_true  = np.asarray(y_true)
        y_score = np.asarray(y_score)

        unique_classes = classes or sorted(set(y_true.tolist()))
        n_classes      = len(unique_classes)

        plt.figure(figsize=(7, 5))

        if n_classes == 2:
            # Binary
            scores_1d = y_score[:, 1] if y_score.ndim == 2 else y_score
            fpr, tpr, _ = roc_curve(y_true, scores_1d, pos_label=unique_classes[1])
            auc_val     = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc_val:.4f})")
        else:
            # Multi-class OvR
            y_bin = label_binarize(y_true, classes=unique_classes)
            for i, cls in enumerate(unique_classes):
                scores_i = y_score[:, i] if y_score.ndim == 2 else y_score
                fpr, tpr, _ = roc_curve(y_bin[:, i], scores_i)
                auc_val     = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=1.5, label=f"Class {cls} (AUC={auc_val:.3f})")

        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        self._save("roc_auc_curve")
        self._show()

    def skew_plot(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        cols: list[str] | None = None,
        max_cols: int = 6,
    ) -> None:
        """
        Plot before/after distributions for skew-corrected columns.

        Parameters
        ----------
        df_before : pd.DataFrame — raw numeric data (pre-transform)
        df_after  : pd.DataFrame — transformed data
        cols      : list[str], optional — specific columns to show
        max_cols  : int — cap the number of subplots to avoid huge figures
        """
        num_cols = df_before.select_dtypes(include=np.number).columns.tolist()
        cols = list(cols or num_cols)[:max_cols]

        if not cols:
            logger.warning("skew_plot: no numeric columns found.")
            return

        n   = len(cols)
        fig, axes = plt.subplots(n, 2, figsize=(10, 3 * n))
        if n == 1:
            axes = [axes]

        for i, col in enumerate(cols):
            if col not in df_before.columns or col not in df_after.columns:
                continue
            skew_before = float(df_before[col].skew())
            skew_after  = float(df_after[col].skew()) if col in df_after.columns else float("nan")

            sns.histplot(df_before[col].dropna(), bins=30, kde=True, ax=axes[i][0], color="steelblue")
            axes[i][0].set_title(f"{col}  [Before]  skew={skew_before:.2f}")

            if col in df_after.columns:
                sns.histplot(df_after[col].dropna(), bins=30, kde=True, ax=axes[i][1], color="darkorange")
                axes[i][1].set_title(f"{col}  [After]   skew={skew_after:.2f}")

        plt.suptitle("Skew Correction: Before vs After", y=1.01)
        plt.tight_layout()
        self._save("skew_correction")
        self._show()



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
