"""Data fetching and preprocessing for pairs trading."""

import logging
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_prices(ticker: str, start_date: str, end_date: str) -> pd.Series:
    """
    Fetch adjusted close prices for a single ticker.

    Args:
        ticker: Stock symbol (e.g., "PLD")
        start_date: ISO format date string "YYYY-MM-DD"
        end_date: ISO format date string "YYYY-MM-DD"

    Returns:
        pd.Series with DatetimeIndex and adjusted close prices.
        Series name should be the ticker.

    Raises:
        ValueError: If ticker not found or insufficient data.
    """
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    except Exception as e:
        raise ValueError(f"Failed to fetch data for {ticker}: {e}")

    if data.empty:
        raise ValueError(f"No data found for ticker {ticker}")

    # Handle different yfinance column formats
    if isinstance(data.columns, pd.MultiIndex):
        # Multi-level columns: try ('Adj Close', ticker) or ('Close', ticker)
        if 'Adj Close' in data.columns.get_level_values(0):
            adj_close = data['Adj Close']
            if isinstance(adj_close, pd.DataFrame):
                adj_close = adj_close.iloc[:, 0]
        elif 'Close' in data.columns.get_level_values(0):
            adj_close = data['Close']
            if isinstance(adj_close, pd.DataFrame):
                adj_close = adj_close.iloc[:, 0]
        else:
            raise ValueError(f"No price column found for {ticker}")
    else:
        # Single-level columns
        if 'Adj Close' in data.columns:
            adj_close = data['Adj Close']
        elif 'Close' in data.columns:
            adj_close = data['Close']
        else:
            raise ValueError(f"No price column found for {ticker}")

    prices = adj_close.dropna()
    prices.name = ticker

    if len(prices) == 0:
        raise ValueError(f"No valid price data for {ticker}")

    # Check for data gaps
    _check_data_gaps(prices, ticker)

    return prices


def _check_data_gaps(prices: pd.Series, ticker: str) -> None:
    """Log warning if there are gaps > 5 trading days."""
    if len(prices) < 2:
        return

    # Calculate business day differences
    date_diffs = prices.index.to_series().diff()
    max_gap = date_diffs.max()

    # More than 7 calendar days suggests > 5 trading days
    if max_gap > pd.Timedelta(days=7):
        logger.warning(f"Data gap > 5 trading days detected for {ticker}")


def fetch_pair_prices(
    ticker_a: str,
    ticker_b: str,
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Fetch adjusted close prices for a pair of tickers.

    Args:
        ticker_a: First stock symbol
        ticker_b: Second stock symbol
        start_date: ISO format date string
        end_date: ISO format date string

    Returns:
        pd.DataFrame with DatetimeIndex and columns [ticker_a, ticker_b].
        Rows with any NaN values should be dropped.

    Raises:
        ValueError: If either ticker not found or insufficient overlapping data.
    """
    prices_a = fetch_prices(ticker_a, start_date, end_date)
    prices_b = fetch_prices(ticker_b, start_date, end_date)

    # Combine into DataFrame
    df = pd.DataFrame({ticker_a: prices_a, ticker_b: prices_b})

    # Drop rows with any NaN
    df = df.dropna()

    if len(df) == 0:
        raise ValueError(f"No overlapping data between {ticker_a} and {ticker_b}")

    return df


def validate_data(prices: pd.DataFrame, min_observations: int = 252) -> bool:
    """
    Validate that price data meets minimum requirements.

    Args:
        prices: DataFrame from fetch_pair_prices
        min_observations: Minimum number of rows required

    Returns:
        True if valid, raises ValueError otherwise.
    """
    if len(prices) < min_observations:
        raise ValueError(
            f"Insufficient data: {len(prices)} observations, "
            f"minimum required is {min_observations}"
        )
    return True
