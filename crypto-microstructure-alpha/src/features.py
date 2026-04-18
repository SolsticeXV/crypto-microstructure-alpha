"""Microstructure feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig, FeatureConfig
from src.preprocessing import resample_book
from src.utils import seconds_to_periods


def build_feature_matrix(
    book: pd.DataFrame,
    trades: pd.DataFrame | None,
    data_config: DataConfig,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """Build a time-indexed feature matrix from book and trade data.

    All rolling features use only current and past observations. The target is
    added later, keeping feature construction free of future information.
    """

    book_grid = resample_book(book, data_config)
    features = _book_features(book_grid, data_config, feature_config)
    trade_features = _trade_features(trades, features.index, data_config, feature_config)
    return features.join(trade_features, how="left").fillna(_neutral_fill_values(trade_features))


def _book_features(
    book: pd.DataFrame,
    data_config: DataConfig,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """Create top-of-book, imbalance, return and volatility features."""

    out = book.copy()
    out["mid"] = (out["best_bid"] + out["best_ask"]) / 2.0
    out["spread"] = out["best_ask"] - out["best_bid"]
    out["relative_spread"] = out["spread"] / out["mid"]

    depth_sum = out["bid_size"] + out["ask_size"]
    out["book_imbalance"] = (out["bid_size"] - out["ask_size"]) / depth_sum.replace(0, np.nan)
    out["book_imbalance"] = out["book_imbalance"].fillna(0.0).clip(-1.0, 1.0)
    out["book_imbalance_change"] = out["book_imbalance"].diff()

    # More displayed size at the best bid than the best ask can proxy for local
    # buying pressure, especially at very short horizons.
    out["bid_ask_size_ratio"] = out["bid_size"] / out["ask_size"].replace(0, np.nan)
    out["bid_ask_size_ratio"] = out["bid_ask_size_ratio"].replace([np.inf, -np.inf], np.nan)

    for window in feature_config.return_windows_seconds:
        periods = seconds_to_periods(window, data_config.resample_freq)
        out[f"return_{window}s"] = out["mid"].pct_change(periods=periods)

    one_period_return = out["mid"].pct_change()
    for window in feature_config.volatility_windows_seconds:
        periods = seconds_to_periods(window, data_config.resample_freq)
        out[f"volatility_{window}s"] = one_period_return.rolling(
            periods,
            min_periods=max(2, periods // 3),
        ).std()

    return out


def _trade_features(
    trades: pd.DataFrame | None,
    target_index: pd.DatetimeIndex,
    data_config: DataConfig,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """Aggregate recent trade flow into rolling features."""

    base = pd.DataFrame(index=target_index)
    if trades is None or trades.empty:
        return _empty_trade_features(base, feature_config)

    trades = trades.copy()
    trades["buy_volume"] = trades["quantity"] * trades["is_buy"]
    trades["sell_volume"] = trades["quantity"] * trades["is_sell"]
    trades["signed_volume"] = trades["buy_volume"] - trades["sell_volume"]
    trades["trade_count"] = 1

    per_bar = trades.resample(data_config.resample_freq).agg(
        buy_volume=("buy_volume", "sum"),
        sell_volume=("sell_volume", "sum"),
        total_volume=("quantity", "sum"),
        signed_volume=("signed_volume", "sum"),
        trade_count=("trade_count", "sum"),
    )
    per_bar = per_bar.reindex(target_index).fillna(0.0)

    out = pd.DataFrame(index=target_index)
    for window in feature_config.trade_windows_seconds:
        periods = seconds_to_periods(window, data_config.resample_freq)
        buy_volume = per_bar["buy_volume"].rolling(periods, min_periods=1).sum()
        sell_volume = per_bar["sell_volume"].rolling(periods, min_periods=1).sum()
        total_volume = per_bar["total_volume"].rolling(periods, min_periods=1).sum()
        trade_count = per_bar["trade_count"].rolling(periods, min_periods=1).sum()

        out[f"trade_buy_volume_{window}s"] = buy_volume
        out[f"trade_sell_volume_{window}s"] = sell_volume
        out[f"trade_total_volume_{window}s"] = total_volume
        out[f"trade_count_{window}s"] = trade_count
        out[f"avg_trade_size_{window}s"] = (total_volume / trade_count.replace(0, np.nan)).fillna(0.0)

        # Signed aggressive volume captures whether recent market orders mostly
        # lifted asks or hit bids.
        denom = buy_volume + sell_volume
        out[f"trade_imbalance_{window}s"] = (
            (buy_volume - sell_volume) / denom.replace(0, np.nan)
        ).fillna(0.0)

    return out


def _empty_trade_features(base: pd.DataFrame, feature_config: FeatureConfig) -> pd.DataFrame:
    """Return zero-valued trade features when no trade file is available."""

    out = base.copy()
    for window in feature_config.trade_windows_seconds:
        out[f"trade_buy_volume_{window}s"] = 0.0
        out[f"trade_sell_volume_{window}s"] = 0.0
        out[f"trade_total_volume_{window}s"] = 0.0
        out[f"trade_count_{window}s"] = 0.0
        out[f"avg_trade_size_{window}s"] = 0.0
        out[f"trade_imbalance_{window}s"] = 0.0
    return out


def _neutral_fill_values(df: pd.DataFrame) -> dict[str, float]:
    """Neutral values for trade features that may be absent after joining."""

    return {column: 0.0 for column in df.columns}

