"""CSV loading and optional synthetic sample-data generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PathConfig
from src.utils import normalise_columns


@dataclass(frozen=True)
class RawMarketData:
    """Container for raw book and trade data."""

    book: pd.DataFrame
    trades: pd.DataFrame | None


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV and normalise column names."""

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return normalise_columns(pd.read_csv(path))


def load_market_data(
    book_path: Path,
    trades_path: Path | None,
) -> RawMarketData:
    """Load raw top-of-book and optional trade CSVs."""

    book = load_csv(book_path)
    trades = None
    if trades_path is not None and trades_path.exists():
        trades = load_csv(trades_path)
    return RawMarketData(book=book, trades=trades)


def save_processed_dataset(df: pd.DataFrame, path: Path) -> None:
    """Persist the feature/target matrix."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True)


def load_processed_dataset(path: Path) -> pd.DataFrame:
    """Load a previously saved feature/target matrix."""

    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.set_index("timestamp").sort_index()


def generate_synthetic_raw_data(
    paths: PathConfig,
    n_seconds: int = 14_400,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate toy raw CSVs for smoke-testing the pipeline.

    This is not research data and should not be used to make performance
    claims. It only creates plausible-looking fields so the full project can be
    run immediately after cloning.
    """

    rng = np.random.default_rng(seed)
    paths.raw_data_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    timestamps = pd.date_range(start, periods=n_seconds, freq="1s")

    latent_pressure = np.zeros(n_seconds)
    shocks = rng.normal(0.0, 0.08, n_seconds)
    for i in range(1, n_seconds):
        latent_pressure[i] = 0.985 * latent_pressure[i - 1] + shocks[i]
    latent_pressure = np.tanh(latent_pressure)

    bid_size = rng.lognormal(mean=2.3 + 0.35 * latent_pressure, sigma=0.45)
    ask_size = rng.lognormal(mean=2.3 - 0.35 * latent_pressure, sigma=0.45)
    imbalance = (bid_size - ask_size) / (bid_size + ask_size)

    noise = rng.normal(0.0, 0.00006, n_seconds)
    predictive_component = 0.000015 * np.roll(imbalance, 1)
    returns = noise + predictive_component
    returns[0] = 0.0

    mid = 42_000.0 * np.exp(np.cumsum(returns))
    spread = rng.uniform(0.6, 2.2, n_seconds)
    best_bid = mid - spread / 2.0
    best_ask = mid + spread / 2.0

    book = pd.DataFrame(
        {
            "timestamp": timestamps,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_size": bid_size,
            "ask_size": ask_size,
        }
    )

    trade_rows: list[dict[str, object]] = []
    for i, ts in enumerate(timestamps):
        trade_count = rng.poisson(2.5)
        side_prob = float(np.clip(0.50 + 0.25 * latent_pressure[i], 0.05, 0.95))
        for _ in range(trade_count):
            is_buy = rng.random() < side_prob
            offset_ms = int(rng.integers(0, 1_000))
            price = best_ask[i] if is_buy else best_bid[i]
            price += rng.normal(0.0, 0.15)
            quantity = float(rng.lognormal(mean=-1.0, sigma=0.8))
            trade_rows.append(
                {
                    "timestamp": ts + pd.Timedelta(milliseconds=offset_ms),
                    "price": price,
                    "quantity": quantity,
                    "side": "buy" if is_buy else "sell",
                }
            )

    trades = pd.DataFrame(trade_rows)
    book_path = paths.default_book_csv
    trades_path = paths.default_trades_csv
    book.to_csv(book_path, index=False)
    trades.to_csv(trades_path, index=False)
    return book_path, trades_path
