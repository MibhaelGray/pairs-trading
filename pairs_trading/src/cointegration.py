"""Cointegration testing and hedge ratio estimation."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


@dataclass
class CointegrationResult:
    is_cointegrated: bool      # True if p_value < threshold
    p_value: float             # ADF test p-value
    test_statistic: float      # ADF test statistic
    critical_values: dict      # {"1%": x, "5%": y, "10%": z}
    hedge_ratio: float         # beta from regression
    intercept: float           # alpha from regression
    half_life: float           # Mean reversion half-life in days
    residuals: pd.Series       # Regression residuals (the spread)


def test_cointegration(
    prices_a: pd.Series,
    prices_b: pd.Series,
    significance_level: float = 0.05
) -> CointegrationResult:
    """
    Run Engle-Granger cointegration test.

    Method:
        1. Take log of both price series
        2. Regress log(A) = alpha + beta*log(B) + epsilon using OLS
        3. Run Engle-Granger cointegration test via statsmodels coint()
        4. Calculate half-life from AR(1) fit on residuals

    Args:
        prices_a: Price series for asset A (dependent variable)
        prices_b: Price series for asset B (independent variable)
        significance_level: p-value threshold for cointegration (default 0.05)

    Returns:
        CointegrationResult dataclass with all test outputs.

    Notes:
        - Use statsmodels OLS for regression (hedge ratio, intercept, residuals)
        - Use statsmodels coint() for proper Engle-Granger critical values
        - Half-life = -log(2) / log(phi) where phi is AR(1) coefficient
        - If phi >= 1, set half_life to infinity (np.inf)
    """
    # Align indices
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    # Take log of prices
    log_a = np.log(prices_a)
    log_b = np.log(prices_b)

    # OLS regression: log(A) = alpha + beta * log(B) + epsilon
    X = sm.add_constant(log_b)
    model = sm.OLS(log_a, X)
    results = model.fit()

    intercept = results.params.iloc[0]
    hedge_ratio = results.params.iloc[1]
    residuals = results.resid
    residuals.name = 'spread'

    # Engle-Granger cointegration test (proper critical values for residual-based test)
    coint_t, p_value, crit_values = coint(log_a, log_b)
    test_statistic = coint_t
    critical_values = {
        "1%": crit_values[0],
        "5%": crit_values[1],
        "10%": crit_values[2]
    }

    # Calculate half-life from AR(1) fit
    half_life = _calculate_half_life(residuals)

    is_cointegrated = p_value < significance_level

    return CointegrationResult(
        is_cointegrated=is_cointegrated,
        p_value=p_value,
        test_statistic=test_statistic,
        critical_values=critical_values,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        half_life=half_life,
        residuals=residuals
    )


def _calculate_half_life(residuals: pd.Series) -> float:
    """Calculate mean reversion half-life from AR(1) fit."""
    # Regress spread(t) on spread(t-1)
    spread_lag = residuals.shift(1)
    spread_current = residuals

    # Drop NaN
    valid_idx = ~(spread_lag.isna() | spread_current.isna())
    spread_lag = spread_lag[valid_idx]
    spread_current = spread_current[valid_idx]

    if len(spread_lag) < 2:
        return np.inf

    X = sm.add_constant(spread_lag)
    model = sm.OLS(spread_current, X)
    results = model.fit()

    phi = results.params.iloc[1]

    # Handle edge cases
    if phi >= 1:
        return np.inf
    elif phi <= 0:
        return 0.0  # Instant reversion, suspicious
    else:
        half_life = -np.log(2) / np.log(phi)
        return half_life


def estimate_hedge_ratio(
    prices_a: pd.Series,
    prices_b: pd.Series
) -> tuple[float, float]:
    """
    Estimate hedge ratio using OLS on log prices.

    This is a convenience function that extracts just the hedge ratio
    without running the full ADF test.

    Args:
        prices_a: Price series for asset A
        prices_b: Price series for asset B

    Returns:
        Tuple of (hedge_ratio, intercept)
    """
    # Align indices
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    # Take log of prices
    log_a = np.log(prices_a)
    log_b = np.log(prices_b)

    # OLS regression
    X = sm.add_constant(log_b)
    model = sm.OLS(log_a, X)
    results = model.fit()

    intercept = results.params.iloc[0]
    hedge_ratio = results.params.iloc[1]

    return hedge_ratio, intercept


def rolling_cointegration(
    prices_a: pd.Series,
    prices_b: pd.Series,
    window: int = 252,
    step: int = 21
) -> pd.DataFrame:
    """
    Calculate rolling cointegration statistics.

    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        window: Lookback window in days (default 252 = 1 year)
        step: Days between calculations (default 21 = ~1 month)

    Returns:
        pd.DataFrame with columns:
            - date: End date of each window
            - p_value: ADF p-value
            - hedge_ratio: Estimated beta
            - half_life: Mean reversion half-life

        Index should be the date column.
    """
    # Align indices
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    results = []
    dates = prices_a.index

    for i in range(window, len(dates), step):
        end_idx = i
        start_idx = i - window

        window_a = prices_a.iloc[start_idx:end_idx]
        window_b = prices_b.iloc[start_idx:end_idx]

        try:
            coint_result = test_cointegration(window_a, window_b)
            results.append({
                'date': dates[end_idx - 1],
                'p_value': coint_result.p_value,
                'hedge_ratio': coint_result.hedge_ratio,
                'half_life': coint_result.half_life
            })
        except Exception:
            # Skip windows that fail
            continue

    if not results:
        return pd.DataFrame(columns=['date', 'p_value', 'hedge_ratio', 'half_life'])

    df = pd.DataFrame(results)
    df = df.set_index('date')

    return df
