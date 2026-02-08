"""Tests for cointegration module."""

import numpy as np
import pandas as pd
import pytest

from src.cointegration import (
    test_cointegration as run_cointegration_test,
    estimate_hedge_ratio,
    rolling_cointegration,
    CointegrationResult
)


def create_cointegrated_series(n: int = 500, hedge_ratio: float = 1.5, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Create synthetic cointegrated price series."""
    np.random.seed(seed)

    # Create a random walk for B
    returns_b = np.random.normal(0.0005, 0.02, n)
    log_b = np.cumsum(returns_b)
    prices_b = np.exp(log_b) * 100

    # Create A as cointegrated with B plus stationary noise
    noise = np.zeros(n)
    phi = 0.9  # AR(1) coefficient for mean reversion
    for i in range(1, n):
        noise[i] = phi * noise[i-1] + np.random.normal(0, 0.02)

    log_a = hedge_ratio * log_b + 0.5 + noise  # intercept = 0.5
    prices_a = np.exp(log_a) * 100

    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    series_a = pd.Series(prices_a, index=dates, name='A')
    series_b = pd.Series(prices_b, index=dates, name='B')

    return series_a, series_b


def create_random_walks(n: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Create two independent random walks (not cointegrated)."""
    np.random.seed(seed)

    # Two independent random walks
    returns_a = np.random.normal(0.0005, 0.02, n)
    returns_b = np.random.normal(0.0003, 0.025, n)

    prices_a = np.exp(np.cumsum(returns_a)) * 100
    prices_b = np.exp(np.cumsum(returns_b)) * 50

    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    series_a = pd.Series(prices_a, index=dates, name='A')
    series_b = pd.Series(prices_b, index=dates, name='B')

    return series_a, series_b


class TestCointegration:
    """Tests for test_cointegration function."""

    def test_cointegrated_series_detected(self):
        """Test that cointegrated series are correctly identified."""
        prices_a, prices_b = create_cointegrated_series()
        result = run_cointegration_test(prices_a, prices_b)

        assert isinstance(result, CointegrationResult)
        assert result.is_cointegrated == True
        assert result.p_value < 0.05

    def test_random_walks_not_cointegrated(self):
        """Test that independent random walks are not identified as cointegrated."""
        prices_a, prices_b = create_random_walks()
        result = run_cointegration_test(prices_a, prices_b)

        assert result.is_cointegrated == False
        assert result.p_value > 0.05

    def test_hedge_ratio_estimation(self):
        """Test that hedge ratio is estimated correctly."""
        true_hedge_ratio = 1.5
        prices_a, prices_b = create_cointegrated_series(hedge_ratio=true_hedge_ratio)
        result = run_cointegration_test(prices_a, prices_b)

        # Should be close to true value (within 20%)
        assert abs(result.hedge_ratio - true_hedge_ratio) / true_hedge_ratio < 0.2

    def test_half_life_reasonable(self):
        """Test that half-life is within reasonable bounds for cointegrated series."""
        prices_a, prices_b = create_cointegrated_series()
        result = run_cointegration_test(prices_a, prices_b)

        # Half-life should be positive and finite for cointegrated series
        assert result.half_life > 0
        assert result.half_life < np.inf
        # Should be in reasonable range (not too fast, not too slow)
        assert 1 < result.half_life < 100

    def test_critical_values_present(self):
        """Test that critical values are returned."""
        prices_a, prices_b = create_cointegrated_series()
        result = run_cointegration_test(prices_a, prices_b)

        assert '1%' in result.critical_values
        assert '5%' in result.critical_values
        assert '10%' in result.critical_values

    def test_residuals_returned(self):
        """Test that residuals are returned with correct length."""
        prices_a, prices_b = create_cointegrated_series(n=300)
        result = run_cointegration_test(prices_a, prices_b)

        assert len(result.residuals) == 300
        assert isinstance(result.residuals, pd.Series)

    def test_custom_significance_level(self):
        """Test with different significance level."""
        prices_a, prices_b = create_cointegrated_series()
        result_005 = run_cointegration_test(prices_a, prices_b, significance_level=0.05)
        result_001 = run_cointegration_test(prices_a, prices_b, significance_level=0.01)

        # Same p-value, different is_cointegrated potentially
        assert result_005.p_value == result_001.p_value


class TestEstimateHedgeRatio:
    """Tests for estimate_hedge_ratio function."""

    def test_hedge_ratio_accuracy(self):
        """Test hedge ratio estimation accuracy."""
        true_hedge_ratio = 2.0
        prices_a, prices_b = create_cointegrated_series(hedge_ratio=true_hedge_ratio)

        hedge_ratio, intercept = estimate_hedge_ratio(prices_a, prices_b)

        assert abs(hedge_ratio - true_hedge_ratio) / true_hedge_ratio < 0.2

    def test_returns_tuple(self):
        """Test that function returns tuple of (hedge_ratio, intercept)."""
        prices_a, prices_b = create_cointegrated_series()
        result = estimate_hedge_ratio(prices_a, prices_b)

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], (float, np.floating))
        assert isinstance(result[1], (float, np.floating))


class TestRollingCointegration:
    """Tests for rolling_cointegration function."""

    def test_rolling_returns_dataframe(self):
        """Test that rolling cointegration returns a DataFrame."""
        prices_a, prices_b = create_cointegrated_series(n=600)
        result = rolling_cointegration(prices_a, prices_b, window=252, step=21)

        assert isinstance(result, pd.DataFrame)
        assert 'p_value' in result.columns
        assert 'hedge_ratio' in result.columns
        assert 'half_life' in result.columns

    def test_rolling_correct_number_of_points(self):
        """Test that rolling produces expected number of data points."""
        prices_a, prices_b = create_cointegrated_series(n=600)
        result = rolling_cointegration(prices_a, prices_b, window=252, step=21)

        # Should have approximately (600 - 252) / 21 points
        expected_approx = (600 - 252) // 21
        assert len(result) >= expected_approx - 1
        assert len(result) <= expected_approx + 1

    def test_rolling_empty_with_insufficient_data(self):
        """Test that rolling returns empty DataFrame with insufficient data."""
        prices_a, prices_b = create_cointegrated_series(n=100)
        result = rolling_cointegration(prices_a, prices_b, window=252, step=21)

        assert len(result) == 0

    def test_rolling_values_reasonable(self):
        """Test that rolling values are within reasonable bounds."""
        prices_a, prices_b = create_cointegrated_series(n=600)
        result = rolling_cointegration(prices_a, prices_b, window=252, step=21)

        # P-values should be between 0 and 1
        assert (result['p_value'] >= 0).all()
        assert (result['p_value'] <= 1).all()

        # Hedge ratios should be positive for similar assets
        assert (result['hedge_ratio'] > 0).all()
