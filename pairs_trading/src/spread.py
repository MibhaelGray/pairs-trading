"""Spread construction and z-score calculation."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class SpreadData:
    spread: pd.Series          # The spread series
    z_score: pd.Series         # Standardized z-scores
    spread_mean: pd.Series     # Rolling mean
    spread_std: pd.Series      # Rolling std
    upper_band: pd.Series      # Mean + 2*std
    lower_band: pd.Series      # Mean - 2*std


def construct_spread(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    intercept: float = 0.0
) -> pd.Series:
    """
    Construct the spread from log prices.

    Formula:
        spread = log(A) - hedge_ratio * log(B) - intercept

    Args:
        prices_a: Price series for asset A
        prices_b: Price series for asset B
        hedge_ratio: beta from cointegration regression
        intercept: alpha from cointegration regression (optional, can be 0)

    Returns:
        pd.Series of spread values with same index as inputs.
    """
    # Align indices
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    # Calculate log prices
    log_a = np.log(prices_a)
    log_b = np.log(prices_b)

    # Construct spread
    spread = log_a - hedge_ratio * log_b - intercept
    spread.name = 'spread'

    return spread


def calculate_zscore(
    spread: pd.Series,
    lookback: int = 20
) -> SpreadData:
    """
    Calculate z-score and Bollinger bands for the spread.

    Args:
        spread: Spread series from construct_spread
        lookback: Rolling window for mean/std calculation (default 20 days)

    Returns:
        SpreadData with all computed series.

    Notes:
        - z_score = (spread - rolling_mean) / rolling_std
        - First `lookback - 1` values will be NaN
        - upper_band = spread_mean + 2 * spread_std
        - lower_band = spread_mean - 2 * spread_std
    """
    # Calculate rolling statistics
    spread_mean = spread.rolling(window=lookback).mean()
    spread_std = spread.rolling(window=lookback).std()

    # Handle division by zero
    spread_std_safe = spread_std.replace(0, np.nan)

    # Calculate z-score
    z_score = (spread - spread_mean) / spread_std_safe
    z_score.name = 'z_score'

    # Calculate Bollinger bands
    upper_band = spread_mean + 2 * spread_std
    lower_band = spread_mean - 2 * spread_std

    # Name the series
    spread_mean.name = 'spread_mean'
    spread_std.name = 'spread_std'
    upper_band.name = 'upper_band'
    lower_band.name = 'lower_band'

    return SpreadData(
        spread=spread,
        z_score=z_score,
        spread_mean=spread_mean,
        spread_std=spread_std,
        upper_band=upper_band,
        lower_band=lower_band
    )



def calculate_zscore_lagged(
    spread: pd.Series,
    lookback: int = 252,
) -> SpreadData:
    """
    Calculate z-score using trailing rolling statistics shifted by 1 day.

    At time t the mean and std are computed over [t-lookback, t-1], so the
    current observation never leaks into its own z-score.  The first
    ``lookback`` values will be NaN (warmup period).

    Args:
        spread: Spread series (should include a warmup prefix at least
                ``lookback`` bars long so the first useful z-score is valid).
        lookback: Rolling window for mean/std calculation.

    Returns:
        SpreadData with lagged rolling mean/std and derived z-scores / bands.
    """
    spread_mean = spread.rolling(window=lookback).mean().shift(1)
    spread_std = spread.rolling(window=lookback).std().shift(1)

    spread_std_safe = spread_std.replace(0, np.nan)

    z_score = (spread - spread_mean) / spread_std_safe
    z_score.name = 'z_score'

    upper_band = spread_mean + 2 * spread_std
    lower_band = spread_mean - 2 * spread_std

    spread_mean.name = 'spread_mean'
    spread_std.name = 'spread_std'
    upper_band.name = 'upper_band'
    lower_band.name = 'lower_band'

    return SpreadData(
        spread=spread,
        z_score=z_score,
        spread_mean=spread_mean,
        spread_std=spread_std,
        upper_band=upper_band,
        lower_band=lower_band,
    )


def get_current_state(spread_data: SpreadData) -> dict:
    """
    Get the current (most recent) state of the spread.

    Args:
        spread_data: SpreadData from calculate_zscore

    Returns:
        dict with keys:
            - date: Most recent date
            - spread: Current spread value
            - z_score: Current z-score
            - spread_mean: Current rolling mean
            - spread_std: Current rolling std
    """
    # Get the last valid index
    last_idx = spread_data.spread.index[-1]

    return {
        'date': last_idx,
        'spread': spread_data.spread.iloc[-1],
        'z_score': spread_data.z_score.iloc[-1],
        'spread_mean': spread_data.spread_mean.iloc[-1],
        'spread_std': spread_data.spread_std.iloc[-1]
    }
