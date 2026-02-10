"""Tests for screening module."""

from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from src.screening import (
    SECTOR_UNIVERSES,
    PairScore,
    ScreeningResult,
    fetch_universe_prices,
    screen_pairs,
)


def create_synthetic_universe(n_tickers=4, n_days=300, seed=42):
    """Create synthetic price data for testing screening."""
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")

    # Create a base series and cointegrated pairs
    returns_base = np.random.normal(0.0005, 0.02, n_days)
    log_base = np.cumsum(returns_base)

    data = {}
    tickers = [f"T{i}" for i in range(n_tickers)]

    for i, ticker in enumerate(tickers):
        hedge = 1.0 + 0.3 * i
        noise = np.zeros(n_days)
        phi = 0.85 + 0.05 * (i % 2)  # Some pairs more cointegrated
        for j in range(1, n_days):
            noise[j] = phi * noise[j - 1] + np.random.normal(0, 0.02)
        log_prices = hedge * log_base + noise + i * 0.5
        data[ticker] = np.exp(log_prices) * 100

    return pd.DataFrame(data, index=dates)


class TestSectorUniverses:
    """Tests for SECTOR_UNIVERSES constant."""

    def test_all_sectors_non_empty(self):
        for name, tickers in SECTOR_UNIVERSES.items():
            assert len(tickers) > 0, f"Sector {name} is empty"

    def test_all_sectors_are_lists(self):
        for name, tickers in SECTOR_UNIVERSES.items():
            assert isinstance(tickers, list), f"Sector {name} is not a list"

    def test_expected_sectors_exist(self):
        expected = {"REITs", "Tech", "Banks", "Energy", "Utilities"}
        assert set(SECTOR_UNIVERSES.keys()) == expected

    def test_tickers_are_strings(self):
        for name, tickers in SECTOR_UNIVERSES.items():
            for t in tickers:
                assert isinstance(t, str), f"{t} in {name} is not a string"


class TestFetchUniversePrices:
    """Tests for fetch_universe_prices function."""

    @patch("src.screening.yf.download")
    def test_returns_dataframe_and_failed(self, mock_download):
        dates = pd.date_range("2020-01-01", periods=100, freq="D")
        mock_data = pd.DataFrame(
            {
                ("Adj Close", "A"): np.random.random(100) * 100,
                ("Adj Close", "B"): np.random.random(100) * 100,
                ("Adj Close", "C"): [np.nan] * 100,  # Failed ticker
            },
            index=dates,
        )
        mock_data.columns = pd.MultiIndex.from_tuples(mock_data.columns)
        mock_download.return_value = mock_data

        prices, failed = fetch_universe_prices(["A", "B", "C"], "2020-01-01", "2020-04-10")

        assert isinstance(prices, pd.DataFrame)
        assert "A" in prices.columns
        assert "B" in prices.columns
        assert "C" in failed

    @patch("src.screening.yf.download")
    def test_correct_shape(self, mock_download):
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        mock_data = pd.DataFrame(
            {
                ("Adj Close", "X"): np.random.random(50) * 100,
                ("Adj Close", "Y"): np.random.random(50) * 100,
            },
            index=dates,
        )
        mock_data.columns = pd.MultiIndex.from_tuples(mock_data.columns)
        mock_download.return_value = mock_data

        prices, failed = fetch_universe_prices(["X", "Y"], "2020-01-01", "2020-02-19")

        assert prices.shape[1] == 2
        assert len(failed) == 0

    @patch("src.screening.yf.download")
    def test_empty_download_raises(self, mock_download):
        mock_download.return_value = pd.DataFrame()

        with pytest.raises(ValueError, match="No data returned"):
            fetch_universe_prices(["A", "B"], "2020-01-01", "2020-02-01")


class TestScreenPairs:
    """Tests for screen_pairs function."""

    def test_correct_pair_count(self):
        prices = create_synthetic_universe(n_tickers=4)
        # 4 tickers -> C(4,2) = 6 pairs
        result = screen_pairs(prices)

        assert result.total_pairs_tested == 6

    def test_sorted_by_pvalue(self):
        prices = create_synthetic_universe(n_tickers=5)
        result = screen_pairs(prices)

        p_values = [p.p_value for p in result.pairs]
        assert p_values == sorted(p_values)

    def test_pair_score_fields(self):
        prices = create_synthetic_universe(n_tickers=3)
        result = screen_pairs(prices)

        assert len(result.pairs) > 0
        pair = result.pairs[0]
        assert isinstance(pair, PairScore)
        assert isinstance(pair.ticker_a, str)
        assert isinstance(pair.ticker_b, str)
        assert isinstance(pair.p_value, float)
        assert isinstance(pair.hedge_ratio, float)
        assert isinstance(pair.half_life, float)
        assert isinstance(pair.is_cointegrated, bool)

    def test_cointegrated_count(self):
        prices = create_synthetic_universe(n_tickers=4)
        result = screen_pairs(prices, significance_level=0.10)

        manual_count = sum(1 for p in result.pairs if p.is_cointegrated)
        assert result.cointegrated_count == manual_count

    def test_returns_screening_result(self):
        prices = create_synthetic_universe(n_tickers=3)
        result = screen_pairs(prices)

        assert isinstance(result, ScreeningResult)
        assert isinstance(result.universe, list)
        assert len(result.universe) == 3

    def test_deduplication_via_combinations(self):
        """Ensure no duplicate pairs (A/B and B/A)."""
        prices = create_synthetic_universe(n_tickers=4)
        result = screen_pairs(prices)

        seen = set()
        for p in result.pairs:
            key = tuple(sorted([p.ticker_a, p.ticker_b]))
            assert key not in seen, f"Duplicate pair: {key}"
            seen.add(key)
