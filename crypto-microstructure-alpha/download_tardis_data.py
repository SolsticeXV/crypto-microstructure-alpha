"""Download and convert Tardis.dev BTCUSDT data into this project's raw schema.

This script downloads Binance Spot ``book_ticker`` and ``trades`` CSV datasets
from Tardis.dev, then writes:

- ``data/raw/book.csv``
- ``data/raw/trades.csv``

Those files match the exact schema expected by ``main.py``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

try:
    from tardis_dev import datasets as tardis_datasets_module
except ImportError:
    tardis_datasets_module = None

try:
    from tardis_dev import download_datasets as tardis_download_datasets
except ImportError:
    tardis_download_datasets = None

try:
    from tardis_dev import download as tardis_download
except ImportError:
    tardis_download = None

from src.config import AppConfig
from src.utils import ensure_project_directories, normalise_columns


LOGGER = logging.getLogger("tardis_download")
REQUIRED_DATA_TYPES = ("book_ticker", "trades")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Download and convert Tardis.dev data for the crypto microstructure project."
    )
    parser.add_argument("--exchange", default="binance", help="Tardis exchange id. Default: binance")
    parser.add_argument("--symbol", default="BTCUSDT", help="Instrument symbol. Default: BTCUSDT")
    parser.add_argument(
        "--from-date",
        required=True,
        help="Inclusive start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--to-date",
        required=True,
        help=(
            "Exclusive end date in YYYY-MM-DD format. "
            "Example: use --from-date 2024-01-01 --to-date 2024-01-08 for one week."
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Tardis API key. Historical first-of-month sample dates can be downloaded without it.",
    )
    parser.add_argument(
        "--keep-downloaded-files",
        action="store_true",
        help="Keep the original .csv.gz files in data/raw/tardis after conversion.",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Optional override for the temporary Tardis download directory.",
    )
    return parser.parse_args()


def main() -> None:
    """Download, convert, and save raw files for the main research pipeline."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()
    config = AppConfig()
    ensure_project_directories(config.paths)

    download_dir = args.download_dir or config.paths.tardis_download_dir
    download_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Downloading Tardis datasets: exchange=%s symbol=%s from=%s to=%s",
        args.exchange,
        args.symbol,
        args.from_date,
        args.to_date,
    )
    download_tardis_files(
        exchange=args.exchange,
        symbol=args.symbol,
        from_date=args.from_date,
        to_date=args.to_date,
        api_key=args.api_key,
        download_dir=download_dir,
    )

    LOGGER.info("Converting downloaded Tardis files into project schema.")
    book_df = convert_book_ticker_files(
        files=find_downloaded_files(download_dir, args.exchange, "book_ticker", args.symbol)
    )
    trades_df = convert_trade_files(
        files=find_downloaded_files(download_dir, args.exchange, "trades", args.symbol)
    )

    save_project_raw_files(book_df, trades_df, config.paths.default_book_csv, config.paths.default_trades_csv)

    if not args.keep_downloaded_files:
        LOGGER.info("Removing downloaded .csv.gz staging files from %s", download_dir)
        cleanup_downloaded_files(download_dir, args.exchange, args.symbol)

    LOGGER.info("Done. You can now run: python main.py")


def download_tardis_files(
    exchange: str,
    symbol: str,
    from_date: str,
    to_date: str,
    api_key: str | None,
    download_dir: Path,
) -> None:
    """Download Tardis CSV datasets into a local staging directory.

    Tardis documents that ``to_date`` is non-inclusive, so callers should pass
    the day after the last desired session.
    """

    kwargs = {
        "exchange": exchange,
        "data_types": list(REQUIRED_DATA_TYPES),
        "from_date": from_date,
        "to_date": to_date,
        "symbols": [symbol],
        "api_key": api_key,
        "download_dir": str(download_dir),
    }

    if tardis_datasets_module is not None and hasattr(tardis_datasets_module, "download"):
        tardis_datasets_module.download(**kwargs)
        return

    if tardis_download_datasets is not None:
        tardis_download_datasets(
            exchange=exchange,
            data_types=list(REQUIRED_DATA_TYPES),
            from_date=from_date,
            to_date=to_date,
            symbols=[symbol],
            api_key=api_key,
            download_dir=str(download_dir),
        )
        return

    if tardis_download is not None:
        tardis_download(**kwargs)
        return

    raise ImportError(
        "Could not find a supported Tardis download function. "
        "Please reinstall the package with: pip install --upgrade tardis-dev"
    )


def find_downloaded_files(download_dir: Path, exchange: str, data_type: str, symbol: str) -> list[Path]:
    """Locate all downloaded files for a given exchange/data type/symbol."""

    patterns = [
        f"*{exchange}*{data_type}*{symbol}*.csv.gz",
        f"*{data_type}*{symbol}*.csv.gz",
        f"*{symbol}*.csv.gz",
    ]

    matches: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(download_dir.rglob(pattern)):
            if path not in seen and data_type in path.as_posix():
                matches.append(path)
                seen.add(path)

    if not matches:
        raise FileNotFoundError(
            f"No downloaded {data_type} files found under {download_dir} for {exchange} {symbol}."
        )
    return matches


def convert_book_ticker_files(files: list[Path]) -> pd.DataFrame:
    """Convert Tardis book_ticker files into the schema expected by ``main.py``."""

    df = load_many_gzip_csv(files)
    df = df.rename(
        columns={
            "bid_price": "best_bid",
            "ask_price": "best_ask",
            "bid_amount": "bid_size",
            "ask_amount": "ask_size",
        }
    )

    required = ["timestamp", "best_bid", "best_ask", "bid_size", "ask_size"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Tardis book_ticker data is missing required columns: {missing}")

    out = df[required].copy()
    out["timestamp"] = parse_tardis_timestamp(out["timestamp"])
    out = out.dropna(subset=["timestamp"])
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return out


def convert_trade_files(files: list[Path]) -> pd.DataFrame:
    """Convert Tardis trades files into the schema expected by ``main.py``."""

    df = load_many_gzip_csv(files)
    df = df.rename(columns={"amount": "quantity"})

    required = ["timestamp", "price", "quantity", "side"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Tardis trades data is missing required columns: {missing}")

    out = df[required].copy()
    out["timestamp"] = parse_tardis_timestamp(out["timestamp"])
    out["side"] = out["side"].astype(str).str.strip().str.lower()
    out = out[out["side"].isin(["buy", "sell"])].copy()
    out = out.dropna(subset=["timestamp"])
    out = out.sort_values("timestamp")
    return out


def load_many_gzip_csv(files: list[Path]) -> pd.DataFrame:
    """Read and concatenate multiple gzip-compressed CSVs."""

    frames = [normalise_columns(pd.read_csv(path, compression="gzip")) for path in sorted(files)]
    if not frames:
        raise FileNotFoundError("No CSV files provided for loading.")
    return pd.concat(frames, ignore_index=True)


def parse_tardis_timestamp(series: pd.Series) -> pd.Series:
    """Convert Tardis UTC microsecond timestamps into pandas datetimes."""

    numeric = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numeric, unit="us", utc=True, errors="coerce")


def save_project_raw_files(
    book_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    book_path: Path,
    trades_path: Path,
) -> None:
    """Write converted book and trade files for the research pipeline."""

    book_path.parent.mkdir(parents=True, exist_ok=True)
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    book_df.to_csv(book_path, index=False)
    trades_df.to_csv(trades_path, index=False)
    LOGGER.info("Saved %s rows to %s", len(book_df), book_path)
    LOGGER.info("Saved %s rows to %s", len(trades_df), trades_path)


def cleanup_downloaded_files(download_dir: Path, exchange: str, symbol: str) -> None:
    """Delete staged Tardis files downloaded for this run."""

    for path in download_dir.rglob("*.csv.gz"):
        path.unlink(missing_ok=True)

    # Remove empty directories created by the Tardis client.
    for path in sorted(download_dir.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                continue

    download_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.debug("Cleaned staged files for %s %s", exchange, symbol)


if __name__ == "__main__":
    main()
