"""Target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TargetConfig


def add_future_direction_target(df: pd.DataFrame, target_config: TargetConfig) -> pd.DataFrame:
    """Add a future direction classification target.

    The target is 1 if the mid-price return over the configured horizon is
    positive and 0 otherwise. Rows without a full future horizon remain NaN and
    are dropped before modeling.
    """

    if "mid" not in df.columns:
        raise ValueError("Cannot build target without a 'mid' column.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Target construction requires a DatetimeIndex.")

    out = df.sort_index().copy()
    horizon = pd.Timedelta(seconds=target_config.horizon_seconds)
    index_values = out.index.view("int64")
    future_times = (out.index + horizon).view("int64")
    future_positions = np.searchsorted(index_values, future_times, side="left")

    mid_values = out["mid"].to_numpy(dtype=float)
    future_mid = np.full(len(out), np.nan)
    valid = future_positions < len(out)
    future_mid[valid] = mid_values[future_positions[valid]]

    future_return = future_mid / mid_values - 1.0
    out["future_mid"] = future_mid
    out[target_config.forward_return_col] = future_return
    out[target_config.target_col] = np.where(
        np.isfinite(future_return),
        (future_return > 0.0).astype(float),
        np.nan,
    )
    return out

