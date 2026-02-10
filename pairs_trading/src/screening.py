"""Pair discovery and screening via pairwise cointegration testing."""

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

from .cointegration import test_cointegration


SECTOR_UNIVERSES = {
    "REITs": ["PLD", "REXR", "AMT", "CCI", "EQIX", "DLR", "SPG", "O", "VICI", "PSA"],
    "Tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AVGO", "ORCL", "CRM"],
    "Banks": ["JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "TFC", "SCHW"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "HES"],
    "Utilities": ["NEE", "SO", "DUK", "D", "AEP", "SRE", "EXC", "XEL", "ED", "WEC"],
}


@dataclass
class PairScore:
    ticker_a: str
    ticker_b: str
    p_value: float
    hedge_ratio: float
    intercept: float
    half_life: float
    is_cointegrated: bool


@dataclass
class ScreeningResult:
    pairs: list[PairScore]
    total_pairs_tested: int
    cointegrated_count: int
    universe: list[str]
    failed_tickers: list[str]


def fetch_universe_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch adjusted close prices for a universe of tickers.

    Args:
        tickers: List of ticker symbols.
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).

    Returns:
        Tuple of (prices DataFrame, list of failed tickers).
    """
    raw = yf.download(tickers, start=start_date, end=end_date, progress=False)

    if raw.empty:
        raise ValueError("No data returned for any ticker.")

    # Handle MultiIndex columns from yfinance
    if isinstance(raw.columns, pd.MultiIndex):
        # Try 'Adj Close' first, fall back to 'Close'
        if 'Adj Close' in raw.columns.get_level_values(0):
            prices = raw['Adj Close']
        elif 'Close' in raw.columns.get_level_values(0):
            prices = raw['Close']
        else:
            raise ValueError("No 'Adj Close' or 'Close' columns found.")
    else:
        # Single ticker returns flat columns
        if 'Adj Close' in raw.columns:
            prices = raw[['Adj Close']].rename(columns={'Adj Close': tickers[0]})
        elif 'Close' in raw.columns:
            prices = raw[['Close']].rename(columns={'Close': tickers[0]})
        else:
            raise ValueError("No 'Adj Close' or 'Close' columns found.")

    # Identify failed tickers (all-NaN columns)
    failed_tickers = []
    for col in prices.columns:
        if prices[col].isna().all():
            failed_tickers.append(col)

    # Drop failed tickers
    prices = prices.drop(columns=failed_tickers)

    if prices.empty:
        raise ValueError("All tickers failed to download.")

    # Forward-fill gaps up to 3 days, then drop remaining NaN rows
    prices = prices.ffill(limit=3).dropna()

    return prices, failed_tickers


def screen_pairs(
    prices: pd.DataFrame,
    significance_level: float = 0.05,
) -> ScreeningResult:
    """Screen all pairwise combinations for cointegration.

    Args:
        prices: DataFrame with one column per ticker (aligned, clean).
        significance_level: P-value threshold for cointegration.

    Returns:
        ScreeningResult with pairs sorted by p_value ascending.
    """
    tickers = list(prices.columns)
    pairs = list(itertools.combinations(tickers, 2))
    total_tested = 0
    results = []

    for ticker_a, ticker_b in pairs:
        try:
            coint = test_cointegration(
                prices[ticker_a], prices[ticker_b],
                significance_level=significance_level,
            )
            total_tested += 1
            results.append(PairScore(
                ticker_a=ticker_a,
                ticker_b=ticker_b,
                p_value=float(coint.p_value),
                hedge_ratio=float(coint.hedge_ratio),
                intercept=float(coint.intercept),
                half_life=float(coint.half_life),
                is_cointegrated=bool(coint.is_cointegrated),
            ))
        except Exception:
            total_tested += 1
            continue

    # Sort by p_value ascending
    results.sort(key=lambda p: p.p_value)

    cointegrated_count = sum(1 for p in results if p.is_cointegrated)

    return ScreeningResult(
        pairs=results,
        total_pairs_tested=total_tested,
        cointegrated_count=cointegrated_count,
        universe=tickers,
        failed_tickers=[],
    )
