"""Run the full crypto microstructure research pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import run_long_flat_backtest
from src.config import AppConfig, with_resample_frequency
from src.data_loader import generate_synthetic_raw_data, load_market_data, save_processed_dataset
from src.evaluation import (
    classification_metrics,
    plot_correlation_heatmap,
    plot_equity_curve,
    plot_feature_importance,
    plot_imbalance_bucket_returns,
    plot_imbalance_distribution,
    save_metrics_json,
    save_metrics_table,
    signal_quality_metrics,
)
from src.features import build_feature_matrix
from src.models import (
    chronological_split,
    imbalance_rule_predictions,
    infer_feature_columns,
    fit_supervised_models,
    naive_baseline_predictions,
    predict_positive_probability,
    select_model_by_validation_auc,
)
from src.preprocessing import clean_book_data, clean_trade_data
from src.targets import add_future_direction_target
from src.utils import ensure_project_directories, set_random_seed, setup_logging, write_json


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="BTC/USDT microstructure direction research pipeline.")
    parser.add_argument("--book-csv", type=Path, default=None, help="Path to raw top-of-book CSV.")
    parser.add_argument("--trades-csv", type=Path, default=None, help="Path to raw trades CSV.")
    parser.add_argument("--resample-freq", default="1s", help="Regular sampling frequency, e.g. 1s.")
    parser.add_argument(
        "--generate-sample-data",
        action="store_true",
        help="Generate synthetic raw CSVs for a code smoke test only.",
    )
    parser.add_argument(
        "--sample-seconds",
        type=int,
        default=7_200,
        help="Number of seconds to generate when using --generate-sample-data.",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=None,
        help="Optional fixed strategy threshold. If omitted, the config default is used.",
    )
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA chart generation.")
    return parser.parse_args()


def main() -> None:
    """Execute the end-to-end research workflow."""

    args = parse_args()
    config = with_resample_frequency(AppConfig(), args.resample_freq)
    logger = setup_logging()
    ensure_project_directories(config.paths)
    set_random_seed(config.model.random_state)

    if args.generate_sample_data:
        logger.info("Generating synthetic sample data for smoke-testing.")
        book_path, trades_path = generate_synthetic_raw_data(
            config.paths,
            n_seconds=args.sample_seconds,
            seed=config.model.random_state,
        )
    else:
        book_path = args.book_csv or config.paths.default_book_csv
        trades_path = args.trades_csv
        if trades_path is None and config.paths.default_trades_csv.exists():
            trades_path = config.paths.default_trades_csv

    logger.info("Loading book data from %s", book_path)
    raw = load_market_data(book_path=book_path, trades_path=trades_path)
    if raw.trades is None:
        logger.warning("No trades CSV found. Trade-flow features will be zero-filled.")
    else:
        logger.info("Loading trades data from %s", trades_path)

    logger.info("Cleaning raw market data.")
    book = clean_book_data(raw.book, config.data)
    trades = clean_trade_data(raw.trades, config.data) if raw.trades is not None else None

    logger.info("Building microstructure features.")
    features = build_feature_matrix(book, trades, config.data, config.features)
    dataset = add_future_direction_target(features, config.target)
    dataset = dataset.dropna(subset=[config.target.target_col, "mid", "spread"]).copy()
    dataset[config.target.target_col] = dataset[config.target.target_col].astype(int)
    save_processed_dataset(dataset, config.paths.processed_dataset)

    logger.info("Prepared %d rows after cleaning, feature engineering, and target construction.", len(dataset))
    split = chronological_split(dataset, config.split)
    feature_cols = infer_feature_columns(dataset, config.target.target_col)

    save_run_metadata(config, feature_cols, len(dataset))

    if not args.skip_eda:
        logger.info("Generating EDA charts from the training split only.")
        plot_imbalance_distribution(split.train, config.paths.charts_dir / "imbalance_distribution.png")
        plot_imbalance_bucket_returns(
            split.train,
            config.target.forward_return_col,
            config.paths.charts_dir / "imbalance_bucket_future_returns.png",
        )
        plot_correlation_heatmap(split.train, feature_cols, config.paths.charts_dir / "feature_correlation.png")

    logger.info("Training supervised models.")
    fitted_models = fit_supervised_models(split.train, feature_cols, config.target.target_col, config.model)

    split_frames = {
        "train": split.train.copy(),
        "validation": split.validation.copy(),
        "test": split.test.copy(),
    }
    classification_rows: list[dict[str, object]] = []

    for split_name, split_df in split_frames.items():
        y_true = split_df[config.target.target_col].astype(int)

        y_pred, y_prob = naive_baseline_predictions(split.train, split_df, config.target.target_col)
        classification_rows.append(_metric_row(split_name, "naive_majority", y_true, y_pred, y_prob))

        y_pred, y_prob = imbalance_rule_predictions(split_df, config.model.imbalance_threshold)
        classification_rows.append(_metric_row(split_name, "imbalance_rule", y_true, y_pred, y_prob))
        split_frames[split_name]["prob_imbalance_rule"] = y_prob

        for model_name, model in fitted_models.items():
            y_prob = predict_positive_probability(model, split_df[feature_cols])
            y_pred = (y_prob >= 0.5).astype(int)
            classification_rows.append(_metric_row(split_name, model_name, y_true, y_pred, y_prob))
            split_frames[split_name][f"prob_{model_name}"] = y_prob

    classification_table = save_metrics_table(
        classification_rows,
        config.paths.metrics_dir / "classification_metrics.csv",
    )
    selected_model = select_model_by_validation_auc(classification_table)
    selected_prob_col = f"prob_{selected_model}"
    logger.info("Selected model by validation ROC-AUC: %s", selected_model)

    if args.prob_threshold is not None:
        selected_threshold = args.prob_threshold
        threshold_table = pd.DataFrame()
        logger.info("Using fixed probability threshold %.3f", selected_threshold)
    else:
        selected_threshold = config.backtest.default_probability_threshold
        threshold_table = pd.DataFrame()
        logger.info("Using default probability threshold from config: %.3f", selected_threshold)

    logger.info("Running final test-set backtest.")
    test_result = run_long_flat_backtest(
        split_frames["test"],
        selected_prob_col,
        selected_threshold,
        config.backtest,
    )
    test_result.equity_curve.to_csv(config.paths.metrics_dir / "test_equity_curve.csv", index=True)
    test_result.trades.to_csv(config.paths.metrics_dir / "test_trades.csv", index=False)
    plot_equity_curve(test_result.equity_curve, config.paths.charts_dir / "test_equity_curve.png")
    plot_feature_importance(
        fitted_models[selected_model],
        feature_cols,
        config.paths.charts_dir / "feature_importance.png",
    )

    test_frame = split_frames["test"].copy()
    test_frame["selected_probability"] = test_frame[selected_prob_col]
    test_frame["selected_signal"] = (test_frame["selected_probability"] > selected_threshold).astype(int)
    signal_metrics = signal_quality_metrics(
        test_frame,
        signal_col="selected_signal",
        forward_return_col=config.target.forward_return_col,
    )

    final_metrics = {
        "selected_model": selected_model,
        "selected_probability_column": selected_prob_col,
        "selected_threshold": selected_threshold,
        "classification_metric_file": str(config.paths.metrics_dir / "classification_metrics.csv"),
        "backtest": test_result.metrics,
        "signal_quality": signal_metrics,
    }
    save_metrics_json(final_metrics, config.paths.metrics_dir / "final_test_metrics.json")

    print_summary(final_metrics, config.paths.processed_dataset)


def _metric_row(
    split_name: str,
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, object]:
    """Create one row of classification metrics."""

    row: dict[str, object] = {"split": split_name, "model": model_name}
    row.update(classification_metrics(y_true, y_pred, y_prob))
    return row


def save_run_metadata(config: AppConfig, feature_cols: list[str], row_count: int) -> None:
    """Persist core run assumptions for reproducibility."""

    payload = {
        "row_count": row_count,
        "resample_frequency": config.data.resample_freq,
        "target_horizon_seconds": config.target.horizon_seconds,
        "feature_columns": feature_cols,
        "split": {
            "train_fraction": config.split.train_fraction,
            "validation_fraction": config.split.validation_fraction,
            "test_fraction": config.split.test_fraction,
        },
        "backtest_costs": {
            "fee_bps": config.backtest.fee_bps,
            "slippage_bps": config.backtest.slippage_bps,
            "spread_cross_fraction": config.backtest.spread_cross_fraction,
        },
    }
    write_json(payload, config.paths.metrics_dir / "run_metadata.json")


def print_summary(final_metrics: dict[str, object], processed_path: Path) -> None:
    """Print a concise terminal summary."""

    backtest = final_metrics["backtest"]
    signal_quality = final_metrics["signal_quality"]
    print("\nPipeline complete.")
    print(f"Processed dataset: {processed_path}")
    print(f"Selected model: {final_metrics['selected_model']}")
    print(f"Selected probability threshold: {final_metrics['selected_threshold']:.3f}")
    print(f"Test total return: {backtest['total_return']:.6f}")
    print(f"Test annualized Sharpe: {backtest['annualized_sharpe']:.3f}")
    print(f"Test max drawdown: {backtest['max_drawdown']:.6f}")
    print(f"Number of trades: {backtest['number_of_trades']}")
    print(f"Signal hit rate: {signal_quality['hit_rate_after_signals']}")


if __name__ == "__main__":
    main()
