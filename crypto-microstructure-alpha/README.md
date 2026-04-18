# Crypto Microstructure Alpha

This project tests whether BTC/USDT top-of-book imbalance and recent trade flow contain predictive information for the next 30-second mid-price direction.

The project is designed as a clean quant research pipeline rather than a one-off notebook. It loads raw CSV data, cleans the book and trade records, engineers microstructure features, builds a forward-looking classification target, evaluates baseline and machine-learning models with chronological splits, and converts probabilities into a simple long/flat backtest with transaction costs.

The emphasis is research hygiene: no random time-series shuffling, no same-bar execution, no hidden lookahead, no ignored fees, and no claims of profitability without evidence.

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

If `side` is missing, the code falls back to a tick-rule approximation. That is useful for incomplete datasets but weaker than exchange-provided aggressor flags.

## Methodology

1. Load raw book and trade CSV files.
2. Parse timestamps as UTC and sort chronologically.
3. Remove invalid quotes, non-positive prices, crossed markets, and invalid sizes.
4. Resample book data to a regular grid with limited forward fill to avoid stale quotes.
5. Aggregate trades into rolling time-window features.
6. Create a 30-second future mid-price direction target.
7. Split data chronologically into train, validation, and test sets.
8. Train baseline, logistic-regression, and random-forest models.
9. Select the supervised model using validation ROC-AUC.
10. Select the trading threshold using validation-set backtest results only.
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

These features are intentionally tied to market microstructure. The project avoids unrelated technical indicators such as RSI or MACD because they are not the core research hypothesis.

## Models

The pipeline includes:

- naive majority-class baseline
- rule-based imbalance baseline
- logistic regression with scaling and class balancing
- random forest as a stronger non-linear model

The model set is deliberately small. The goal is to test whether the signal exists, not to hide weak evidence behind model complexity.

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

This is still a simplified backtest. It does not model queue position, partial fills, latency, market impact, exchange outages, or changing fee tiers.

## Outputs

The pipeline writes:

- processed feature/target matrix to `data/processed/features_targets.csv`
- classification metrics to `results/metrics/classification_metrics.csv`
- validation threshold search to `results/metrics/validation_threshold_search.csv`
- final test metrics to `results/metrics/final_test_metrics.json`
- test equity curve to `results/metrics/test_equity_curve.csv`
- completed trades to `results/metrics/test_trades.csv`
- EDA and model charts to `results/charts/`
- manual screenshots for GitHub/project presentation to `results/screenshots/`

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

The `--to-date` argument is exclusive because that is how Tardis documents `datasets.download(...)`. For example, `2024-01-01` to `2024-01-08` downloads seven days ending on January 7, 2024.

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

Synthetic sample data is only for verifying that the pipeline runs. It is not valid evidence of predictive power.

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

The script handles the important Tardis-specific normalization step:

- Tardis CSV timestamps are stored as UTC microseconds since epoch.
- `main.py` expects regular timestamp values in `book.csv` and `trades.csv`.
- `download_tardis_data.py` performs that conversion before saving the files.

## Key Caveats

- Top-of-book data is not full depth-of-book data.
- The trade-side convention must be verified for the specific exchange dataset.
- Tick-rule trade classification is noisy if true aggressor side is unavailable.
- The 30-second labels overlap heavily, so observations are not independent.
- Annualized Sharpe from high-frequency bars can be unstable and should be interpreted carefully.
- Transaction costs can destroy weak short-horizon signals.
- A simple vectorized backtest cannot prove production tradability.

## Possible Next Steps

- Add walk-forward retraining.
- Add purged or embargoed validation around overlapping labels.
- Compare multiple prediction horizons.
- Add out-of-sample days from different volatility regimes.
- Include full order-book depth if available.
- Test maker/taker execution assumptions separately.
- Add calibration diagnostics for predicted probabilities.

## How To Explain This Project In An Interview

"I built a research pipeline to test whether BTC/USDT top-of-book imbalance and recent trade flow predict the next 30-second mid-price direction. The pipeline cleans raw book and trade CSVs, constructs microstructure features using only current and past data, creates a future-return classification target, and uses chronological train/validation/test splits. I compare naive and rule-based baselines against logistic regression and a random forest, then translate probabilities into a long/flat strategy with fees, slippage, spread-crossing costs, and one-bar signal shifting. The point is not to claim easy profitability, but to test whether any statistically measurable signal survives more realistic trading assumptions."

## Best Lines To Put On A CV For This Project

- Built a Python research pipeline for BTC/USDT microstructure prediction using top-of-book imbalance and trade-flow features.
- Engineered leakage-safe short-horizon labels and evaluated models with chronological train/validation/test splits.
- Compared naive, rule-based, logistic-regression, and random-forest models using classification and trading metrics.
- Implemented a cost-aware long/flat backtest with fees, slippage, spread-crossing assumptions, and shifted execution signals.
- Produced reproducible metrics, charts, and research artifacts suitable for quant trading interview discussion.
