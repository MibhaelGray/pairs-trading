"""Tests for spread module."""

import numpy as np
import pandas as pd
import pytest

from src.spread import construct_spread, calculate_zscore, get_current_state, SpreadData


def create_sample_prices(n: int = 100) -> tuple[pd.Series, pd.Series]:
    """Create sample price series for testing."""
    dates = pd.date_range('2020-01-01', periods=n, freq='D')

    # Create simple price series
    prices_a = pd.Series(np.linspace(100, 120, n), index=dates, name='A')
    prices_b = pd.Series(np.linspace(50, 60, n), index=dates, name='B')

    return prices_a, prices_b


class TestConstructSpread:
    """Tests for construct_spread function."""

    def test_spread_construction_basic(self):
        """Test basic spread construction."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0, intercept=0.0)

        assert isinstance(spread, pd.Series)
        assert len(spread) == len(prices_a)
        assert spread.name == 'spread'

    def test_spread_formula_correct(self):
        """Test that spread formula is correctly applied."""
        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        prices_a = pd.Series([100, 110, 105, 115, 120], index=dates, name='A')
        prices_b = pd.Series([50, 55, 52, 57, 60], index=dates, name='B')

        hedge_ratio = 1.5
        intercept = 0.1

        spread = construct_spread(prices_a, prices_b, hedge_ratio, intercept)

        # Manual calculation for first point
        expected_0 = np.log(100) - 1.5 * np.log(50) - 0.1
        assert np.isclose(spread.iloc[0], expected_0)

    def test_spread_with_zero_intercept(self):
        """Test spread construction with zero intercept."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0, intercept=0.0)

        # Should be log(A) - log(B) when hedge_ratio=1
        expected = np.log(prices_a) - np.log(prices_b)
        np.testing.assert_array_almost_equal(spread.values, expected.values)

    def test_spread_handles_different_hedge_ratios(self):
        """Test spread with different hedge ratios."""
        prices_a, prices_b = create_sample_prices()

        spread_1 = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        spread_2 = construct_spread(prices_a, prices_b, hedge_ratio=2.0)

        # Spreads should be different
        assert not np.allclose(spread_1.values, spread_2.values)


class TestCalculateZscore:
    """Tests for calculate_zscore function."""

    def test_returns_spread_data(self):
        """Test that function returns SpreadData dataclass."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        result = calculate_zscore(spread, lookback=20)

        assert isinstance(result, SpreadData)

    def test_zscore_mean_zero_after_warmup(self):
        """Test that z-score has approximately zero mean (on rolling window)."""
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', periods=500, freq='D')
        spread = pd.Series(np.random.randn(500).cumsum() * 0.01, index=dates)

        result = calculate_zscore(spread, lookback=20)

        # Skip NaN values at start
        valid_z = result.z_score.dropna()

        # Mean should be close to 0
        assert abs(valid_z.mean()) < 0.5

    def test_nan_at_start(self):
        """Test that first lookback-1 values are NaN."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)

        lookback = 20
        result = calculate_zscore(spread, lookback=lookback)

        # First lookback-1 values should be NaN
        assert result.z_score.iloc[:lookback-1].isna().all()

    def test_bands_correctly_positioned(self):
        """Test that Bollinger bands are at correct positions."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        result = calculate_zscore(spread, lookback=20)

        # Upper band should be mean + 2*std
        expected_upper = result.spread_mean + 2 * result.spread_std
        np.testing.assert_array_almost_equal(
            result.upper_band.dropna().values,
            expected_upper.dropna().values
        )

        # Lower band should be mean - 2*std
        expected_lower = result.spread_mean - 2 * result.spread_std
        np.testing.assert_array_almost_equal(
            result.lower_band.dropna().values,
            expected_lower.dropna().values
        )

    def test_zscore_formula_correct(self):
        """Test that z-score formula is correctly applied."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        result = calculate_zscore(spread, lookback=20)

        # Verify z-score calculation is consistent with spread and rolling stats
        idx = 50
        computed_z = (result.spread.iloc[idx] - result.spread_mean.iloc[idx]) / result.spread_std.iloc[idx]

        # The z-score should match this manual calculation
        assert np.isclose(result.z_score.iloc[idx], computed_z, rtol=1e-10)

    def test_handles_zero_std(self):
        """Test that zero standard deviation is handled gracefully."""
        dates = pd.date_range('2020-01-01', periods=50, freq='D')
        # Constant spread for first 20 values
        spread_values = [1.0] * 25 + list(np.random.randn(25) * 0.01 + 1.0)
        spread = pd.Series(spread_values, index=dates)

        result = calculate_zscore(spread, lookback=20)

        # Should have NaN where std is zero, or be finite
        assert pd.isna(result.z_score.iloc[19]) or np.isfinite(result.z_score.iloc[19])


class TestGetCurrentState:
    """Tests for get_current_state function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        spread_data = calculate_zscore(spread, lookback=20)

        result = get_current_state(spread_data)

        assert isinstance(result, dict)

    def test_contains_required_keys(self):
        """Test that returned dict contains all required keys."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        spread_data = calculate_zscore(spread, lookback=20)

        result = get_current_state(spread_data)

        required_keys = ['date', 'spread', 'z_score', 'spread_mean', 'spread_std']
        for key in required_keys:
            assert key in result

    def test_values_are_latest(self):
        """Test that values correspond to the most recent date."""
        prices_a, prices_b = create_sample_prices()
        spread = construct_spread(prices_a, prices_b, hedge_ratio=1.0)
        spread_data = calculate_zscore(spread, lookback=20)

        result = get_current_state(spread_data)

        # Date should be the last date
        assert result['date'] == spread_data.spread.index[-1]

        # Values should match last values
        assert result['spread'] == spread_data.spread.iloc[-1]
        # Handle NaN comparison properly
        if pd.isna(spread_data.z_score.iloc[-1]):
            assert pd.isna(result['z_score'])
        else:
            assert result['z_score'] == spread_data.z_score.iloc[-1]
