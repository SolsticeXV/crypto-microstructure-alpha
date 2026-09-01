"""Baselines, model training, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ModelConfig, SplitConfig


@dataclass(frozen=True)
class TimeSeriesSplitData:
    """Chronological train/validation/test datasets."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


NON_FEATURE_COLUMNS = {
    "future_mid",
    "future_return_30s",
    "target_30s",
    "best_bid",
    "best_ask",
}


def chronological_split(df: pd.DataFrame, split_config: SplitConfig) -> TimeSeriesSplitData:
    """Split observations in time order.

    Random shuffling would leak market regimes across train and test sets. A
    chronological split is the minimum standard for time-series research.
    """

    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    total = split_config.train_fraction + split_config.validation_fraction + split_config.test_fraction
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {total:.4f}")

    n = len(df)
    if n < 100:
        raise ValueError("Not enough rows after cleaning/targeting for a meaningful split.")

    train_end = int(n * split_config.train_fraction)
    validation_end = train_end + int(n * split_config.validation_fraction)
    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:validation_end].copy()
    test = df.iloc[validation_end:].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty train/validation/test segment.")
    return TimeSeriesSplitData(train=train, validation=validation, test=test)


def infer_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Infer numeric feature columns while excluding labels and future fields."""

    excluded = set(NON_FEATURE_COLUMNS) | {target_col}
    feature_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in excluded and not col.startswith("future_")
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found.")
    return feature_cols


def make_logistic_regression(config: ModelConfig) -> Pipeline:
    """Create an interpretable logistic-regression pipeline."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=config.logistic_c,
                    class_weight="balanced",
                    max_iter=2_000,
                    solver="lbfgs",
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def make_random_forest(config: ModelConfig) -> Pipeline:
    """Create a compact tree-based model."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=config.tree_n_estimators,
                    max_depth=config.tree_max_depth,
                    min_samples_leaf=config.tree_min_samples_leaf,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def fit_supervised_models(
    train: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    config: ModelConfig,
) -> dict[str, Pipeline]:
    """Fit logistic regression and random forest models."""

    y_train = train[target_col].astype(int)
    if y_train.nunique() < 2:
        raise ValueError("Training target contains only one class; cannot fit classifiers.")

    x_train = train[feature_cols]
    models = {
        "logistic_regression": make_logistic_regression(config),
        "random_forest": make_random_forest(config),
    }
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def predict_positive_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    """Return P(target=1) for a fitted classifier."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    decision = model.decision_function(x)
    return 1.0 / (1.0 + np.exp(-decision))


def naive_baseline_predictions(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    target_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict the majority class from the training set."""

    positive_rate = float(train[target_col].mean())
    predicted_class = int(positive_rate >= 0.5)
    y_pred = np.full(len(evaluation), predicted_class, dtype=int)
    y_prob = np.full(len(evaluation), positive_rate, dtype=float)
    return y_pred, y_prob


def imbalance_rule_predictions(
    evaluation: pd.DataFrame,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple rule: predict up when top-of-book imbalance exceeds a threshold."""

    if "book_imbalance" not in evaluation.columns:
        raise ValueError("Imbalance baseline requires 'book_imbalance'.")
    imbalance = evaluation["book_imbalance"].fillna(0.0).clip(-1.0, 1.0)
    y_pred = (imbalance > threshold).astype(int).to_numpy()
    y_prob = ((imbalance + 1.0) / 2.0).to_numpy()
    return y_pred, y_prob


def select_model_by_validation_auc(
    metrics: pd.DataFrame,
    candidate_models: tuple[str, ...] = ("logistic_regression", "random_forest"),
) -> str:
    """Select a supervised model using validation ROC-AUC, then F1 as fallback."""

    validation_metrics = metrics[
        (metrics["split"] == "validation") & (metrics["model"].isin(candidate_models))
    ].copy()
    if validation_metrics.empty:
        raise ValueError("No validation metrics available for model selection.")

    if validation_metrics["roc_auc"].notna().any():
        row = validation_metrics.sort_values(["roc_auc", "f1"], ascending=False).iloc[0]
    else:
        row = validation_metrics.sort_values(["f1", "accuracy"], ascending=False).iloc[0]
    return str(row["model"])

