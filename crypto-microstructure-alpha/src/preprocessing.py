"""Data cleaning and regularisation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig
from src.utils import require_columns, seconds_to_periods


BOOK_COLUMNS = ["timestamp", "best_bid", "best_ask", "bid_size", "ask_size"]
TRADE_COLUMNS = ["timestamp", "price", "quantity"]


def parse_timestamp_index(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    """Return a DataFrame indexed by a UTC timestamp column."""

    require_columns(df, [timestamp_col], "input data")
    out = df.copy()
    out[timestamp_col] = parse_timestamp_series(out[timestamp_col])
    out = out.dropna(subset=[timestamp_col])
    out = out.set_index(timestamp_col).sort_index()
    out.index.name = "timestamp"
    return out


def clean_book_data(book: pd.DataFrame, data_config: DataConfig) -> pd.DataFrame:
    """Clean top-of-book observations."""

    book = standardise_book_columns(book)
    require_columns(book, BOOK_COLUMNS, "book data")
    out = parse_timestamp_index(book, data_config.timestamp_col)

    numeric_cols = ["best_bid", "best_ask", "bid_size", "ask_size"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=numeric_cols)
    out = out[
        (out["best_bid"] > 0)
        & (out["best_ask"] > 0)
        & (out["best_ask"] > out["best_bid"])
        & (out["bid_size"] >= 0)
        & (out["ask_size"] >= 0)
    ]

    # Multiple book updates can share a timestamp. Keep the last observed state
    # before resampling to avoid creating duplicate rows.
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def clean_trade_data(trades: pd.DataFrame, data_config: DataConfig) -> pd.DataFrame:
    """Clean trades and standardise aggressor side.

    If side is absent, the code applies a tick-rule approximation: upticks are
    buyer-initiated and downticks are seller-initiated. That assumption is
    common but noisy and should be replaced with exchange aggressor flags when
    available.
    """

    trades = standardise_trade_columns(trades)
    require_columns(trades, TRADE_COLUMNS, "trade data")
    out = parse_timestamp_index(trades, data_config.timestamp_col)

    for col in ["price", "quantity"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["price", "quantity"])
    out = out[(out["price"] > 0) & (out["quantity"] > 0)].sort_index()

    if "side" in out.columns:
        out["side"] = out["side"].astype(str).str.strip().str.lower()
        out["side"] = out["side"].replace(
            {
                "b": "buy",
                "buyer": "buy",
                "bid": "buy",
                "ask_lift": "buy",
                "s": "sell",
                "seller": "sell",
                "ask": "sell",
                "bid_hit": "sell",
            }
        )
        out.loc[~out["side"].isin(["buy", "sell"]), "side"] = "unknown"
        out["side_source"] = "provided"
    else:
        price_diff = out["price"].diff()
        tick_sign = np.sign(price_diff).replace(0, np.nan).ffill().fillna(0)
        out["side"] = np.where(tick_sign > 0, "buy", np.where(tick_sign < 0, "sell", "unknown"))
        out["side_source"] = "tick_rule"

    out["is_buy"] = out["side"].eq("buy").astype(int)
    out["is_sell"] = out["side"].eq("sell").astype(int)
    return out


def resample_book(book: pd.DataFrame, data_config: DataConfig) -> pd.DataFrame:
    """Resample top-of-book data to a regular grid with limited forward fill."""

    periods = seconds_to_periods(
        data_config.max_quote_staleness_seconds,
        data_config.resample_freq,
    )
    out = book.resample(data_config.resample_freq).last().ffill(limit=periods)
    out = out.dropna(subset=["best_bid", "best_ask", "bid_size", "ask_size"])
    return out


def standardise_book_columns(book: pd.DataFrame) -> pd.DataFrame:
    """Map common raw book schemas into the project's canonical column names.

    Supported variants include:
    - project-native schema: timestamp, best_bid, best_ask, bid_size, ask_size
    - Binance bookTicker style: best_bid_price, best_bid_qty, best_ask_price,
      best_ask_qty, transaction_time/event_time
    - Tardis book_ticker style: bid_price, ask_price, bid_amount, ask_amount
    """

    out = book.copy()
    rename_map = {
        "best_bid_price": "best_bid",
        "best_ask_price": "best_ask",
        "best_bid_qty": "bid_size",
        "best_ask_qty": "ask_size",
        "bid_price": "best_bid",
        "ask_price": "best_ask",
        "bid_amount": "bid_size",
        "ask_amount": "ask_size",
    }
    out = out.rename(columns={key: value for key, value in rename_map.items() if key in out.columns})

    # If both event_time and transaction_time exist, prefer transaction_time as
    # the economic event timestamp for the quote update.
    if "transaction_time" in book.columns:
        out["timestamp"] = book["transaction_time"]
    elif "event_time" in book.columns and "timestamp" not in out.columns:
        out["timestamp"] = book["event_time"]
    elif "time" in book.columns and "timestamp" not in out.columns:
        out["timestamp"] = book["time"]
    return out


def standardise_trade_columns(trades: pd.DataFrame) -> pd.DataFrame:
    """Map common raw trade schemas into the project's canonical column names.

    Supported variants include:
    - project-native schema: timestamp, price, quantity, side
    - Binance raw trades: time, qty, is_buyer_maker
    - Tardis trades: timestamp, price, amount, side
    """

    out = trades.copy()
    rename_map = {
        "qty": "quantity",
        "amount": "quantity",
        "time": "timestamp",
    }
    out = out.rename(columns={key: value for key, value in rename_map.items() if key in out.columns})

    if "is_buyer_maker" in out.columns and "side" not in out.columns:
        maker_flag = out["is_buyer_maker"].astype(str).str.strip().str.lower()
        # Binance's isBuyerMaker=True means the buyer posted liquidity, so the
        # aggressor was a seller. We convert to aggressor side because the
        # feature pipeline interprets buy/sell as trade-initiator direction.
        out["side"] = np.where(
            maker_flag.isin(["true", "1"]),
            "sell",
            np.where(maker_flag.isin(["false", "0"]), "buy", "unknown"),
        )
    return out


def parse_timestamp_series(series: pd.Series) -> pd.Series:
    """Parse timestamps from strings or integer epoch values.

    The code accepts:
    - ISO-like timestamps
    - epoch seconds
    - epoch milliseconds
    - epoch microseconds
    """

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
    else:
        numeric = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")

    numeric_non_null = numeric.dropna()
    if not numeric_non_null.empty and len(numeric_non_null) >= max(10, int(0.8 * len(series.dropna()))):
        magnitude = float(numeric_non_null.abs().median())
        if magnitude >= 1e14:
            return pd.to_datetime(numeric, unit="us", utc=True, errors="coerce")
        if magnitude >= 1e11:
            return pd.to_datetime(numeric, unit="ms", utc=True, errors="coerce")
        if magnitude >= 1e9:
            return pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")

    return pd.to_datetime(series, utc=True, errors="coerce")
