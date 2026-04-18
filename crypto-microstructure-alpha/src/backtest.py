"""Simple long/flat backtest with explicit transaction costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import BacktestConfig


SECONDS_PER_YEAR_CRYPTO = 365.0 * 24.0 * 60.0 * 60.0


@dataclass(frozen=True)
class BacktestResult:
    """Backtest outputs."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float]


def run_long_flat_backtest(
    df: pd.DataFrame,
    probability_col: str,
    threshold: float,
    config: BacktestConfig,
) -> BacktestResult:
    """Run a long/flat strategy from predicted probabilities.

    Execution convention:
    - Features observed at timestamp t produce a desired signal at t.
    - The strategy can only hold that position from the next bar onward.
    - This one-bar shift prevents same-timestamp lookahead in execution.
    - Every entry/exit pays fees, slippage, and estimated spread crossing.
    """

    required = {"mid", "spread", probability_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Backtest data missing columns: {sorted(missing)}")

    bt = df.sort_index().copy()
    signal = (bt[probability_col] > threshold).astype(float)
    position = signal.shift(1).fillna(0.0)
    if not position.empty:
        position.iloc[-1] = 0.0

    mid_return_next = (bt["mid"].shift(-1) / bt["mid"] - 1.0).fillna(0.0)
    turnover = position.diff().abs()
    if not turnover.empty:
        turnover.iloc[0] = abs(position.iloc[0])

    relative_spread = (bt["spread"] / bt["mid"]).clip(lower=0.0).fillna(0.0)
    fixed_cost = (config.fee_bps + config.slippage_bps) / 10_000.0
    one_way_cost = fixed_cost + config.spread_cross_fraction * relative_spread

    gross_return = position * mid_return_next
    cost_return = turnover * one_way_cost
    net_return = gross_return - cost_return
    equity = (1.0 + net_return).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    equity_curve = pd.DataFrame(
        {
            "probability": bt[probability_col],
            "signal": signal,
            "position": position,
            "mid_return_next": mid_return_next,
            "gross_return": gross_return,
            "cost_return": cost_return,
            "net_return": net_return,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=bt.index,
    )

    trades = extract_trade_returns(equity_curve)
    metrics = backtest_metrics(equity_curve, trades)
    metrics["threshold"] = float(threshold)
    metrics["fee_bps"] = float(config.fee_bps)
    metrics["slippage_bps"] = float(config.slippage_bps)
    metrics["spread_cross_fraction"] = float(config.spread_cross_fraction)
    return BacktestResult(equity_curve=equity_curve, trades=trades, metrics=metrics)


def backtest_metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float]:
    """Compute trading-relevant metrics."""

    net_returns = equity_curve["net_return"].dropna()
    total_return = float(equity_curve["equity"].iloc[-1] - 1.0) if not equity_curve.empty else np.nan
    max_drawdown = float(equity_curve["drawdown"].min()) if not equity_curve.empty else np.nan
    periods_per_year = _estimate_periods_per_year(equity_curve.index)

    if net_returns.std(ddof=0) > 0 and np.isfinite(periods_per_year):
        sharpe = float(net_returns.mean() / net_returns.std(ddof=0) * np.sqrt(periods_per_year))
    else:
        sharpe = np.nan

    number_of_trades = int(len(trades))
    average_trade_return = float(trades["trade_return"].mean()) if number_of_trades else np.nan
    trade_hit_rate = float((trades["trade_return"] > 0).mean()) if number_of_trades else np.nan

    return {
        "total_return": total_return,
        "annualized_sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "number_of_trades": number_of_trades,
        "average_trade_return": average_trade_return,
        "trade_hit_rate": trade_hit_rate,
        "average_period_return": float(net_returns.mean()) if not net_returns.empty else np.nan,
        "period_return_std": float(net_returns.std(ddof=0)) if not net_returns.empty else np.nan,
    }


def extract_trade_returns(equity_curve: pd.DataFrame) -> pd.DataFrame:
    """Extract completed long trade returns from the net return stream."""

    rows: list[dict[str, object]] = []
    position = equity_curve["position"].to_numpy()
    net_returns = equity_curve["net_return"].to_numpy()
    index = equity_curve.index

    in_trade = False
    start_idx = 0
    compounded = 1.0

    for i in range(len(equity_curve)):
        prev_position = position[i - 1] if i > 0 else 0.0
        curr_position = position[i]

        if not in_trade and curr_position > 0 and prev_position == 0:
            in_trade = True
            start_idx = i
            compounded = 1.0

        if in_trade:
            compounded *= 1.0 + net_returns[i]

        if in_trade and curr_position == 0 and prev_position > 0:
            rows.append(
                {
                    "entry_time": index[start_idx],
                    "exit_time": index[i],
                    "holding_period_seconds": (index[i] - index[start_idx]).total_seconds(),
                    "trade_return": compounded - 1.0,
                }
            )
            in_trade = False

    if in_trade:
        rows.append(
            {
                "entry_time": index[start_idx],
                "exit_time": index[-1],
                "holding_period_seconds": (index[-1] - index[start_idx]).total_seconds(),
                "trade_return": compounded - 1.0,
            }
        )

    return pd.DataFrame(rows)


def select_threshold_by_validation_backtest(
    validation_df: pd.DataFrame,
    probability_col: str,
    thresholds: tuple[float, ...],
    config: BacktestConfig,
) -> tuple[float, pd.DataFrame]:
    """Select a probability threshold using validation-set trading results only."""

    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        result = run_long_flat_backtest(validation_df, probability_col, threshold, config)
        rows.append(result.metrics)

    table = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    eligible = table[table["number_of_trades"] >= config.min_trades_for_threshold_selection].copy()
    if eligible.empty:
        eligible = table.copy()

    if eligible["annualized_sharpe"].notna().any():
        selected = eligible.sort_values(["annualized_sharpe", "total_return"], ascending=False).iloc[0]
    else:
        selected = eligible.sort_values("total_return", ascending=False).iloc[0]
    return float(selected["threshold"]), table


def _estimate_periods_per_year(index: pd.Index) -> float:
    """Estimate annualisation factor from median timestamp spacing."""

    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return np.nan
    deltas = index.to_series().diff().dt.total_seconds().dropna()
    median_seconds = float(deltas.median())
    if median_seconds <= 0:
        return np.nan
    return SECONDS_PER_YEAR_CRYPTO / median_seconds

