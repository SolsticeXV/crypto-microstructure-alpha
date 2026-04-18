"""Model, signal, and chart evaluation utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

# Use a non-interactive backend so chart generation works cleanly in headless
# or console-only environments and does not depend on Tkinter.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.utils import write_json


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, float]:
    """Compute classification metrics with robust one-class handling."""

    y_true_array = np.asarray(y_true).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true_array, y_pred),
        "precision": precision_score(y_true_array, y_pred, zero_division=0),
        "recall": recall_score(y_true_array, y_pred, zero_division=0),
        "f1": f1_score(y_true_array, y_pred, zero_division=0),
        "roc_auc": np.nan,
    }
    if y_prob is not None and len(np.unique(y_true_array)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true_array, y_prob)
    return metrics


def signal_quality_metrics(
    df: pd.DataFrame,
    signal_col: str,
    forward_return_col: str,
) -> dict[str, float]:
    """Evaluate forward returns conditional on a signal.

    Prediction metrics are not enough for trading: a classifier can have decent
    accuracy while its positive signals are too small or too costly to trade.
    """

    signal = df[signal_col].astype(bool)
    forward_returns = df.loc[signal, forward_return_col].dropna()
    if forward_returns.empty:
        return {
            "signal_count": 0,
            "signal_rate": 0.0,
            "hit_rate_after_signals": np.nan,
            "average_forward_return_after_signals": np.nan,
            "median_forward_return_after_signals": np.nan,
        }
    return {
        "signal_count": int(signal.sum()),
        "signal_rate": float(signal.mean()),
        "hit_rate_after_signals": float((forward_returns > 0).mean()),
        "average_forward_return_after_signals": float(forward_returns.mean()),
        "median_forward_return_after_signals": float(forward_returns.median()),
    }


def save_metrics_table(rows: list[dict[str, object]], path: Path) -> pd.DataFrame:
    """Save metrics rows to CSV and return the DataFrame."""

    metrics = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(path, index=False)
    return metrics


def save_metrics_json(metrics: dict[str, object], path: Path) -> None:
    """Save metrics to a JSON file."""

    write_json(metrics, path)


def plot_imbalance_distribution(df: pd.DataFrame, path: Path) -> None:
    """Plot the empirical distribution of top-of-book imbalance."""

    _prepare_plot_path(path)
    plt.figure(figsize=(9, 5))
    plt.hist(df["book_imbalance"].dropna(), bins=60, color="#2f6f8f", edgecolor="white")
    plt.axvline(0.0, color="black", linewidth=1)
    plt.title("Top-of-Book Imbalance Distribution")
    plt.xlabel("(Bid size - Ask size) / (Bid size + Ask size)")
    plt.ylabel("Observations")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_imbalance_bucket_returns(
    df: pd.DataFrame,
    forward_return_col: str,
    path: Path,
    n_buckets: int = 10,
) -> None:
    """Plot mean future return by imbalance quantile bucket."""

    _prepare_plot_path(path)
    plot_df = df[["book_imbalance", forward_return_col]].dropna().copy()
    plot_df["bucket"] = pd.qcut(plot_df["book_imbalance"], q=n_buckets, duplicates="drop")
    bucket_returns = plot_df.groupby("bucket", observed=True)[forward_return_col].mean()

    plt.figure(figsize=(11, 5))
    labels = [f"{interval.left:.2f}\nto {interval.right:.2f}" for interval in bucket_returns.index]
    plt.bar(range(len(bucket_returns)), bucket_returns.values, color="#6f9f5f")
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(range(len(bucket_returns)), labels, fontsize=8)
    plt.title("Mean 30-Second Future Return by Imbalance Bucket")
    plt.xlabel("Imbalance quantile bucket")
    plt.ylabel("Mean future return")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    feature_cols: list[str],
    path: Path,
    max_features: int = 25,
) -> None:
    """Plot a compact feature correlation heatmap using matplotlib only."""

    _prepare_plot_path(path)
    selected = feature_cols[:max_features]
    corr = df[selected].corr()

    plt.figure(figsize=(11, 9))
    image = plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(image, fraction=0.046, pad=0.04)
    plt.xticks(range(len(selected)), selected, rotation=90, fontsize=7)
    plt.yticks(range(len(selected)), selected, fontsize=7)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_equity_curve(equity_curve: pd.DataFrame, path: Path) -> None:
    """Plot cumulative strategy return."""

    _prepare_plot_path(path)
    plt.figure(figsize=(10, 5))
    plt.plot(equity_curve.index, equity_curve["equity"], color="#2f6f8f", linewidth=1.5)
    plt.title("Backtest Equity Curve")
    plt.xlabel("Time")
    plt.ylabel("Cumulative return multiple")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_cols: list[str], path: Path, top_n: int = 20) -> bool:
    """Plot feature importance or absolute logistic coefficients when available."""

    _prepare_plot_path(path)
    estimator = model.named_steps.get("model", model)

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        title = "Random Forest Feature Importance"
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_[0])
        title = "Absolute Logistic Regression Coefficients"
    else:
        return False

    importance = (
        pd.DataFrame({"feature": feature_cols, "importance": values})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance", ascending=True)
    )

    plt.figure(figsize=(9, 6))
    plt.barh(importance["feature"], importance["importance"], color="#8f5f4a")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return True


def _prepare_plot_path(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
