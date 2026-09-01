# Crypto Microstructure Alpha

Tests whether BTC/USDT top-of-book imbalance and recent trade flow predict the direction of the mid-price 30 seconds ahead.

The code runs as a research pipeline rather than a single notebook. It loads raw CSV data, cleans the book and trade records, engineers microstructure features, builds a forward-looking classification target, evaluates baseline and machine-learning models on chronological splits, then converts predicted probabilities into a long/flat backtest that charges transaction costs.

The design puts research hygiene ahead of headline results. Nothing shuffles time-series data. No signal executes on the bar that produced it. Fees, slippage and spread-crossing all get charged before any return is reported.

## Research Question

Can top-of-book imbalance and recent aggressive trade flow predict whether BTC/USDT mid-price will be higher 30 seconds in the future?

The classification target is:

```text
target = 1 if mid[t + 30s] / mid[t] - 1 > 0
target = 0 otherwise
mid = (best_bid + best_ask) / 2
```

## Project Structure

```text
crypto-microstructure-alpha/
+-- data/
|   +-- raw/
|   +-- processed/
+-- notebooks/
|   +-- 01_eda.ipynb
|   +-- 02_model_review.ipynb
+-- results/
|   +-- charts/
|   +-- metrics/
|   +-- screenshots/
+-- src/
|   +-- __init__.py
|   +-- config.py
|   +-- data_loader.py
|   +-- preprocessing.py
|   +-- features.py
|   +-- targets.py
|   +-- models.py
|   +-- evaluation.py
|   +-- backtest.py
|   +-- utils.py
+-- download_tardis_data.py
+-- main.py
+-- requirements.txt
+-- README.md
```

## Data Assumptions

The pipeline expects separate CSV files for top-of-book data and trades.

Book CSV fields:

```text
timestamp,best_bid,best_ask,bid_size,ask_size
```

Trade CSV fields:

```text
timestamp,price,quantity,side
```

The `side` field is assumed to mean aggressor side:

```text
buy  = buyer-initiated trade, lifting liquidity at the ask
sell = seller-initiated trade, hitting liquidity at the bid
```

Where `side` is missing, the code falls back to a tick-rule approximation. That covers incomplete datasets, at the cost of being noisier than exchange-provided aggressor flags.

## Methodology

1. Load raw book and trade CSV files.
2. Parse timestamps as UTC and sort chronologically.
3. Remove invalid quotes, non-positive prices, crossed markets, and invalid sizes.
4. Resample book data to a regular grid with limited forward fill, so stale quotes do not propagate.
5. Aggregate trades into rolling time-window features.
6. Create a 30-second future mid-price direction target.
7. Split the data chronologically into train, validation, and test sets.
8. Train baseline, logistic-regression, and random-forest models.
9. Select the supervised model on validation ROC-AUC.
10. Select the trading threshold on validation-set backtest results alone.
11. Run one final test-set backtest with explicit costs.

## Feature Set

Top-of-book features:

- mid-price
- spread
- relative spread
- bid size
- ask size
- top-of-book imbalance
- change in top-of-book imbalance
- bid/ask size ratio
- recent mid-price returns over short windows
- rolling short-term volatility

Trade-flow features:

- recent buy volume
- recent sell volume
- total traded volume
- trade imbalance
- number of trades
- average trade size

Every feature ties back to market microstructure. Indicators such as RSI and MACD sit outside the research hypothesis, so the project leaves them out.

## Models

The pipeline includes:

- naive majority-class baseline
- rule-based imbalance baseline
- logistic regression with scaling and class balancing
- random forest as a stronger non-linear model

The model set stays small on purpose. The question is whether the signal exists, and a larger model zoo would obscure that rather than answer it.

## Backtest Assumptions

The backtest is a simple long/flat strategy:

```text
go long if predicted probability > threshold
otherwise stay flat
```

Execution assumptions:

- signals are shifted by one bar before trading
- no same-timestamp execution
- entries and exits pay fees
- entries and exits pay slippage
- entries and exits pay an estimated spread-crossing cost
- open positions are forced flat at the end of the test period

This remains a simplified backtest. It leaves out queue position, partial fills, latency, market impact, exchange outages, and changing fee tiers.

## Outputs

The pipeline writes:

- processed feature/target matrix to `data/processed/features_targets.csv`
- classification metrics to `results/metrics/classification_metrics.csv`
- validation threshold search to `results/metrics/validation_threshold_search.csv`
- final test metrics to `results/metrics/final_test_metrics.json`
- test equity curve to `results/metrics/test_equity_curve.csv`
- completed trades to `results/metrics/test_trades.csv`
- EDA and model charts to `results/charts/`
- manual screenshots to `results/screenshots/`

Charts include:

- imbalance distribution
- future return by imbalance bucket
- feature correlation heatmap
- feature importance
- cumulative test equity curve

## How To Run

Create and activate a virtual environment:

```bash
cd crypto-microstructure-alpha
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
cd crypto-microstructure-alpha
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.10 or newer is recommended.

Place raw data in:

```text
data/raw/book.csv
data/raw/trades.csv
```

Or download and convert Tardis.dev data directly into that schema:

```bash
python download_tardis_data.py --from-date 2024-01-01 --to-date 2024-01-08 --api-key YOUR_TARDIS_KEY
```

The downloader fetches Binance Spot `BTCUSDT` `book_ticker` and `trades`, converts Tardis microsecond timestamps to UTC datetimes, maps columns into this project's schema, and writes:

```text
data/raw/book.csv
data/raw/trades.csv
```

The `--to-date` argument is exclusive, matching how Tardis documents `datasets.download(...)`. Passing `2024-01-01` to `2024-01-08` downloads seven days ending on 7 January 2024.

Then run:

```bash
python main.py
```

To override the strategy probability threshold from the command line:

```bash
python main.py --prob-threshold 0.70
```

The current default threshold is `0.65`.

Or pass explicit paths:

```bash
python main.py --book-csv path/to/book.csv --trades-csv path/to/trades.csv
```

For a code smoke test without real data:

```bash
python main.py --generate-sample-data
```

Synthetic sample data checks that the pipeline runs. It is not evidence of predictive power.

## Tardis Import Workflow

This repository includes a dedicated downloader/adapter script for Tardis.dev:

```bash
python download_tardis_data.py --from-date 2024-01-01 --to-date 2024-01-08 --api-key YOUR_TARDIS_KEY
```

Default assumptions:

- exchange: `binance`
- symbol: `BTCUSDT`
- data types: `book_ticker` and `trades`

Useful options:

```bash
python download_tardis_data.py --help
```

Examples:

```bash
# Binance BTCUSDT for one week
python download_tardis_data.py --from-date 2024-01-01 --to-date 2024-01-08 --api-key YOUR_TARDIS_KEY

# Keep downloaded .csv.gz staging files under data/raw/tardis
python download_tardis_data.py --from-date 2024-01-01 --to-date 2024-01-08 --api-key YOUR_TARDIS_KEY --keep-downloaded-files
```

The script handles the Tardis-specific normalisation step:

- Tardis CSV timestamps arrive as UTC microseconds since epoch.
- `main.py` expects regular timestamp values in `book.csv` and `trades.csv`.
- `download_tardis_data.py` performs that conversion before saving the files.

## Key Caveats

- Top-of-book data is not full depth-of-book data.
- The trade-side convention needs verifying for each specific exchange dataset.
- Tick-rule trade classification gets noisy where the true aggressor side is unavailable.
- The 30-second labels overlap heavily, so observations are not independent.
- Annualised Sharpe from high-frequency bars is unstable and needs care in interpretation.
- Transaction costs can destroy weak short-horizon signals.
- A simple vectorised backtest cannot prove production tradability.

## Possible Next Steps

- Add walk-forward retraining.
- Add purged or embargoed validation around overlapping labels.
- Compare multiple prediction horizons.
- Add out-of-sample days from different volatility regimes.
- Include full order-book depth if available.
- Test maker/taker execution assumptions separately.
- Add calibration diagnostics for predicted probabilities.
