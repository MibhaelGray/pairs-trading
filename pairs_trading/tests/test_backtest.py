"""Tests for backtest module."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig, Trade, BacktestResult, TrainTestResult,
    run_backtest, run_walk_forward_backtest, run_train_test_backtest
)
from src.signals import SignalConfig


def create_test_prices(n: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Create test price series with known cointegration."""
    np.random.seed(seed)

    dates = pd.date_range('2020-01-01', periods=n, freq='D')

    # Create cointegrated series
    returns_b = np.random.normal(0.0005, 0.02, n)
    log_b = np.cumsum(returns_b)
    prices_b = np.exp(log_b) * 100

    # A is cointegrated with B
    hedge_ratio = 1.5
    noise = np.zeros(n)
    phi = 0.9
    for i in range(1, n):
        noise[i] = phi * noise[i-1] + np.random.normal(0, 0.02)

    log_a = hedge_ratio * log_b + 0.5 + noise
    prices_a = np.exp(log_a) * 100

    series_a = pd.Series(prices_a, index=dates, name='A')
    series_b = pd.Series(prices_b, index=dates, name='B')

    return series_a, series_b


class TestBacktestConfig:
    """Tests for BacktestConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = BacktestConfig()

        assert config.initial_capital == 100000.0
        assert config.cost_per_trade_bps == 10.0
        assert config.slippage_bps == 5.0

    def test_custom_values(self):
        """Test custom configuration values."""
        config = BacktestConfig(
            initial_capital=50000.0,
            cost_per_trade_bps=5.0,
            slippage_bps=2.0
        )

        assert config.initial_capital == 50000.0
        assert config.cost_per_trade_bps == 5.0
        assert config.slippage_bps == 2.0


class TestRunBacktest:
    """Tests for run_backtest function."""

    def test_returns_backtest_result(self):
        """Test that function returns BacktestResult."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        assert isinstance(result, BacktestResult)

    def test_equity_curve_starts_at_initial_capital(self):
        """Test that equity curve starts at initial capital."""
        prices_a, prices_b = create_test_prices()
        config = BacktestConfig(initial_capital=100000.0)
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5,
            config=config
        )

        assert result.equity_curve.iloc[0] == 100000.0

    def test_equity_curve_length(self):
        """Test that equity curve has reasonable length."""
        prices_a, prices_b = create_test_prices(n=300)
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        # Should have equity for most days
        assert len(result.equity_curve) > 100

    def test_total_return_calculation(self):
        """Test that total return is correctly calculated."""
        prices_a, prices_b = create_test_prices()
        config = BacktestConfig(initial_capital=100000.0)
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5,
            config=config
        )

        # Total return should match equity curve
        expected_return = (result.equity_curve.iloc[-1] - 100000.0) / 100000.0
        assert np.isclose(result.total_return, expected_return)

    def test_trades_have_required_fields(self):
        """Test that trades have all required fields."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        if result.trades:
            trade = result.trades[0]
            assert hasattr(trade, 'entry_date')
            assert hasattr(trade, 'exit_date')
            assert hasattr(trade, 'direction')
            assert hasattr(trade, 'entry_z')
            assert hasattr(trade, 'exit_z')
            assert hasattr(trade, 'gross_pnl')
            assert hasattr(trade, 'costs')
            assert hasattr(trade, 'net_pnl')
            assert hasattr(trade, 'return_pct')
            assert hasattr(trade, 'bars_held')

    def test_costs_reduce_returns(self):
        """Test that costs reduce net returns compared to gross."""
        prices_a, prices_b = create_test_prices()

        # Run with costs
        config_costs = BacktestConfig(cost_per_trade_bps=10.0, slippage_bps=5.0)
        result_costs = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5,
            config=config_costs
        )

        # Run without costs
        config_no_costs = BacktestConfig(cost_per_trade_bps=0.0, slippage_bps=0.0)
        result_no_costs = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5,
            config=config_no_costs
        )

        # With costs should have lower return (if there are trades)
        if result_costs.num_trades > 0:
            assert result_costs.total_return <= result_no_costs.total_return

    def test_sharpe_ratio_calculation(self):
        """Test that Sharpe ratio is calculated."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        # Sharpe should be a finite number
        assert np.isfinite(result.sharpe_ratio)

    def test_max_drawdown_calculation(self):
        """Test that max drawdown is calculated."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        # Max drawdown should be between 0 and 1
        assert 0 <= result.max_drawdown <= 1

    def test_win_rate_calculation(self):
        """Test that win rate is calculated correctly."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        if result.num_trades > 0:
            # Win rate should be between 0 and 1
            assert 0 <= result.win_rate <= 1

            # Manual verification
            wins = sum(1 for t in result.trades if t.net_pnl > 0)
            expected_win_rate = wins / result.num_trades
            assert np.isclose(result.win_rate, expected_win_rate)

    def test_no_trades_with_no_signals(self):
        """Test backtest with no trading signals."""
        # Create prices that don't deviate enough for signals
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        prices_a = pd.Series(np.linspace(100, 101, 100), index=dates, name='A')
        prices_b = pd.Series(np.linspace(50, 50.5, 100), index=dates, name='B')

        # High entry threshold
        config = BacktestConfig(signal_config=SignalConfig(entry_threshold=10.0))
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.0,
            intercept=0.0,
            config=config
        )

        assert result.num_trades == 0
        assert result.total_return == 0.0


class TestRunWalkForwardBacktest:
    """Tests for run_walk_forward_backtest function."""

    def test_returns_backtest_result(self):
        """Test that function returns BacktestResult."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63
        )

        assert isinstance(result, BacktestResult)

    def test_equity_curve_exists(self):
        """Test that equity curve is generated."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63
        )

        assert len(result.equity_curve) > 0

    def test_handles_insufficient_data(self):
        """Test handling of insufficient data."""
        prices_a, prices_b = create_test_prices(n=100)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63
        )

        # Should return result with no trades
        assert result.num_trades == 0

    def test_statistics_calculated(self):
        """Test that all statistics are calculated."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63
        )

        assert np.isfinite(result.total_return)
        assert np.isfinite(result.sharpe_ratio)
        assert np.isfinite(result.max_drawdown)


class TestPnLCalculation:
    """Tests for P&L calculation accuracy."""

    def test_cost_calculation(self):
        """Test that costs are correctly calculated."""
        prices_a, prices_b = create_test_prices()
        config = BacktestConfig(
            initial_capital=100000.0,
            cost_per_trade_bps=10.0,
            slippage_bps=5.0
        )
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5,
            config=config
        )

        if result.trades:
            trade = result.trades[0]
            # Costs should be positive
            assert trade.costs > 0

            # Net PnL should be gross PnL minus costs
            # Note: costs include both entry and exit
            assert trade.net_pnl < trade.gross_pnl or trade.gross_pnl <= 0

    def test_return_percentage(self):
        """Test that return percentage is correctly calculated."""
        prices_a, prices_b = create_test_prices()
        result = run_backtest(
            prices_a, prices_b,
            hedge_ratio=1.5,
            intercept=0.5
        )

        if result.trades:
            trade = result.trades[0]
            # Return percentage should be reasonable
            assert -1 < trade.return_pct < 1  # Between -100% and +100%


class TestTrainTestBacktest:
    """Tests for run_train_test_backtest function."""

    def test_returns_train_test_result(self):
        """Test that function returns TrainTestResult."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        assert isinstance(result, TrainTestResult)

    def test_split_index_correct(self):
        """Test that split index matches train_pct."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        expected_split = int(500 * 0.70)
        assert result.split_index == expected_split

    def test_split_date_is_timestamp(self):
        """Test that split_date is a valid timestamp."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        assert isinstance(result.split_date, pd.Timestamp)

    def test_both_results_are_backtest_results(self):
        """Test that train and test results are BacktestResult instances."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        assert isinstance(result.train_result, BacktestResult)
        assert isinstance(result.test_result, BacktestResult)

    def test_train_result_uses_training_data(self):
        """Test that training backtest equity starts at initial capital."""
        prices_a, prices_b = create_test_prices(n=500)
        config = BacktestConfig(initial_capital=100000.0)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
            config=config,
        )

        assert result.train_result.equity_curve.iloc[0] == 100000.0

    def test_train_coint_populated(self):
        """Test that train_coint is populated."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        assert result.train_coint is not None
        assert hasattr(result.train_coint, 'hedge_ratio')
        assert hasattr(result.train_coint, 'p_value')

    def test_overfit_warning_is_bool(self):
        """Test that overfit_warning is a boolean."""
        prices_a, prices_b = create_test_prices(n=500)
        result = run_train_test_backtest(
            prices_a, prices_b,
            train_pct=0.70,
        )

        assert isinstance(result.overfit_warning, bool)
        assert isinstance(result.overfit_message, str)

    def test_different_train_pcts(self):
        """Test with different train percentages."""
        prices_a, prices_b = create_test_prices(n=500)

        for pct in [0.50, 0.60, 0.70, 0.80]:
            result = run_train_test_backtest(
                prices_a, prices_b,
                train_pct=pct,
            )
            assert result.split_index == int(500 * pct)
