from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def relative_strength_index(price: pd.Series, window: int = 14) -> pd.Series:
    change = price.diff()
    gains = change.clip(lower=0.0)
    losses = -change.clip(upper=0.0)
    average_gain = gains.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    average_loss = losses.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + relative_strength)


def build_dataset(
    prices: pd.DataFrame,
    horizon_days: int,
    return_threshold: float,
    windows: Sequence[int],
) -> tuple[pd.DataFrame, list[str]]:
    """Build past-looking predictors and a forward-return classification target."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be positive.")

    data = prices.copy()
    price = data["Adj Close"].astype(float)
    open_price = data["Open"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float).replace(0.0, np.nan)

    daily_return = price.pct_change(fill_method=None)
    log_return = np.log(price / price.shift(1))
    intraday_return = (close - open_price) / open_price
    daily_range = (high - low) / price
    opening_gap = (open_price - close.shift(1)) / close.shift(1)

    feature_frame = pd.DataFrame(index=data.index)
    feature_frame["return_1d"] = daily_return
    feature_frame["log_return_1d"] = log_return
    feature_frame["intraday_return"] = intraday_return
    feature_frame["daily_range"] = daily_range
    feature_frame["opening_gap"] = opening_gap
    feature_frame["body_size"] = (close - open_price).abs() / open_price
    feature_frame["upper_shadow"] = (high - np.maximum(open_price, close)) / open_price
    feature_frame["lower_shadow"] = (np.minimum(open_price, close) - low) / open_price

    for window in sorted(set(int(value) for value in windows)):
        if window < 2:
            raise ValueError("Feature windows must be at least two days.")
        feature_frame[f"price_change_{window}d"] = price.pct_change(window, fill_method=None)
        feature_frame[f"volume_change_{window}d"] = volume.pct_change(window, fill_method=None)
        feature_frame[f"return_mean_{window}d"] = daily_return.rolling(window).mean()
        feature_frame[f"return_volatility_{window}d"] = daily_return.rolling(window).std()
        feature_frame[f"return_skew_{window}d"] = daily_return.rolling(window).skew()
        feature_frame[f"intraday_mean_{window}d"] = intraday_return.rolling(window).mean()
        feature_frame[f"range_mean_{window}d"] = daily_range.rolling(window).mean()
        feature_frame[f"gap_mean_{window}d"] = opening_gap.rolling(window).mean()
        rolling_mean = price.rolling(window).mean()
        rolling_std = price.rolling(window).std()
        feature_frame[f"moving_average_gap_{window}d"] = price / rolling_mean - 1.0
        feature_frame[f"price_zscore_{window}d"] = (price - rolling_mean) / rolling_std

    exponential_12 = price.ewm(span=12, adjust=False).mean()
    exponential_26 = price.ewm(span=26, adjust=False).mean()
    macd = exponential_12 - exponential_26
    feature_frame["macd_scaled"] = macd / price
    feature_frame["macd_signal_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / price
    feature_frame["rsi_14"] = relative_strength_index(price)

    true_range = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1
    ).max(axis=1)
    feature_frame["atr_14"] = true_range.rolling(14).mean() / price

    return_z = (daily_return - daily_return.rolling(20).mean()) / daily_return.rolling(20).std()
    range_z = (daily_range - daily_range.rolling(20).mean()) / daily_range.rolling(20).std()
    volume_z = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    feature_frame["return_zscore_20d"] = return_z
    feature_frame["range_zscore_20d"] = range_z
    feature_frame["volume_zscore_20d"] = volume_z
    feature_frame["return_spike"] = (return_z.abs() > 2.5).astype(int)
    feature_frame["range_spike"] = (range_z.abs() > 2.5).astype(int)
    feature_frame["volume_spike"] = (volume_z.abs() > 2.5).astype(int)

    forward_return = price.shift(-horizon_days) / price - 1.0
    feature_names = list(feature_frame.columns)
    dataset = pd.concat(
        [
            data[["Date"]],
            feature_frame.replace([np.inf, -np.inf], np.nan),
            forward_return.rename("forward_return"),
        ],
        axis=1,
    )
    dataset = dataset.dropna(subset=[*feature_names, "forward_return"]).reset_index(drop=True)
    dataset["target"] = (dataset["forward_return"] > return_threshold).astype(int)
    return dataset, feature_names
