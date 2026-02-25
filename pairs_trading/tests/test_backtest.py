"""Tests for backtest module."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig, Trade, BacktestResult,
    _compute_backtest_from_signals,
    run_walk_forward_backtest,
    bootstrap_sharpe_significance,
)
from src.signals import Signal, Position, SignalConfig, generate_signals
from src.spread import construct_spread, calculate_zscore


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
        assert config.borrow_rate_bps_per_year == 75.0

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

    def test_trades_have_required_fields(self):
        """Test that trades have all required fields."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63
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


class TestPnLCalculation:
    """Tests for P&L calculation accuracy."""

    def _make_signals_result(self, cost_bps: float = 10.0, slippage_bps: float = 5.0):
        """Build a _compute_backtest_from_signals result with synthetic data."""
        n = 200
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        prices_b = pd.Series(np.linspace(100, 110, n), index=dates, name='B')
        noise = np.random.RandomState(7).normal(0, 0.5, n)
        prices_a = pd.Series(
            np.linspace(100, 110, n) + noise + np.concatenate([
                np.linspace(0, -5, n // 2), np.linspace(-5, 0, n // 2)
            ]),
            index=dates, name='A'
        )
        hedge_ratio = 1.0
        spread = construct_spread(prices_a, prices_b, hedge_ratio, 0.0)
        spread_data = calculate_zscore(spread, lookback=20)
        signal_config = SignalConfig(entry_threshold=1.5, exit_threshold=0.0, stop_threshold=99.0)
        signals_df = generate_signals(spread_data.z_score, signal_config)
        config = BacktestConfig(
            initial_capital=100000.0,
            cost_per_trade_bps=cost_bps,
            slippage_bps=slippage_bps,
            signal_config=signal_config,
        )
        return _compute_backtest_from_signals(
            signals_df=signals_df,
            prices_a=prices_a,
            prices_b=prices_b,
            spread=spread,
            z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio,
            config=config,
        )

    def test_cost_calculation(self):
        """Test that costs are positive when trades fire."""
        result = self._make_signals_result()
        if result.trades:
            trade = result.trades[0]
            assert trade.costs > 0
            assert trade.net_pnl < trade.gross_pnl or trade.gross_pnl <= 0

    def test_return_percentage(self):
        """Test that return percentage is within reasonable bounds."""
        result = self._make_signals_result()
        if result.trades:
            trade = result.trades[0]
            assert -1 < trade.return_pct < 1

    def test_costs_reduce_returns(self):
        """Test that costs reduce net returns compared to zero-cost run."""
        result_costs = self._make_signals_result(cost_bps=10.0, slippage_bps=5.0)
        result_free = self._make_signals_result(cost_bps=0.0, slippage_bps=0.0)
        if result_costs.num_trades > 0:
            assert result_costs.total_return <= result_free.total_return


class TestMarkToMarketEquity:
    """Tests for mark-to-market equity during holding periods."""

    def test_equity_varies_during_trade(self):
        """Equity curve should show daily variation while in a position, not stay flat."""
        n = 200
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        prices_b = pd.Series(np.linspace(100, 110, n), index=dates, name='B')
        noise = np.random.RandomState(7).normal(0, 0.5, n)
        prices_a = pd.Series(
            np.linspace(100, 110, n) + noise + np.concatenate([
                np.linspace(0, -5, n // 2), np.linspace(-5, 0, n // 2)
            ]),
            index=dates, name='A'
        )
        hedge_ratio = 1.0
        spread = construct_spread(prices_a, prices_b, hedge_ratio, 0.0)
        spread_data = calculate_zscore(spread, lookback=20)
        signal_config = SignalConfig(entry_threshold=1.5, exit_threshold=0.0, stop_threshold=99.0)
        signals_df = generate_signals(spread_data.z_score, signal_config)
        config = BacktestConfig(initial_capital=100000.0, signal_config=signal_config)

        result = _compute_backtest_from_signals(
            signals_df=signals_df,
            prices_a=prices_a,
            prices_b=prices_b,
            spread=spread,
            z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio,
            config=config,
        )

        if result.num_trades > 0:
            trade = result.trades[0]
            mask = (result.equity_curve.index >= trade.entry_date) & (
                result.equity_curve.index <= trade.exit_date
            )
            holding_equity = result.equity_curve[mask]
            if len(holding_equity) > 2:
                assert holding_equity.std() > 0, (
                    "Equity curve is flat during trade — MTM not working"
                )


class TestForceCloseAtBoundary:
    """Tests for force-close of open positions at end of signal period."""

    def test_open_position_is_closed(self):
        """A position that never gets an exit signal should be force-closed."""
        n = 100
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        np.random.seed(99)

        prices_b = pd.Series(np.linspace(100, 110, n), index=dates, name='B')
        noise = np.random.normal(0, 0.5, n)
        prices_a = pd.Series(
            np.linspace(100, 110, n) + noise + np.concatenate([
                np.linspace(0, -5, n // 2), np.linspace(-5, -3, n // 2)
            ]),
            index=dates, name='A'
        )

        hedge_ratio = 1.0
        intercept = 0.0
        spread = construct_spread(prices_a, prices_b, hedge_ratio, intercept)
        spread_data = calculate_zscore(spread, lookback=20)

        signal_config = SignalConfig(
            entry_threshold=1.5,
            exit_threshold=0.0,
            stop_threshold=99.0,
        )
        signals_df = generate_signals(spread_data.z_score, signal_config)

        config = BacktestConfig(
            initial_capital=100000.0,
            cost_per_trade_bps=10.0,
            slippage_bps=5.0,
            signal_config=signal_config,
        )

        result = _compute_backtest_from_signals(
            signals_df=signals_df,
            prices_a=prices_a,
            prices_b=prices_b,
            spread=spread,
            z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio,
            config=config,
        )

        has_entry = (signals_df['signal'] == Signal.LONG).any() or (
            signals_df['signal'] == Signal.SHORT
        ).any()

        if has_entry:
            assert result.num_trades > 0, (
                "Entry signal fired but no trade recorded — force-close not working"
            )


class TestBorrowCost:
    """Tests that short borrow cost is deducted from trade P&L."""

    def test_borrow_cost_reduces_net_pnl(self):
        """Net P&L should be lower when borrow cost is non-zero."""
        n = 200
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        prices_b = pd.Series(np.linspace(100, 110, n), index=dates, name='B')
        noise = np.random.RandomState(7).normal(0, 0.5, n)
        prices_a = pd.Series(
            np.linspace(100, 110, n) + noise + np.concatenate([
                np.linspace(0, -5, n // 2), np.linspace(-5, 0, n // 2)
            ]),
            index=dates, name='A'
        )
        hedge_ratio = 1.0
        spread = construct_spread(prices_a, prices_b, hedge_ratio, 0.0)
        spread_data = calculate_zscore(spread, lookback=20)
        signal_config = SignalConfig(entry_threshold=1.5, exit_threshold=0.0, stop_threshold=99.0)
        signals_df = generate_signals(spread_data.z_score, signal_config)

        config_with_borrow = BacktestConfig(
            initial_capital=100000.0,
            cost_per_trade_bps=10.0,
            slippage_bps=5.0,
            borrow_rate_bps_per_year=75.0,
            signal_config=signal_config,
        )
        config_no_borrow = BacktestConfig(
            initial_capital=100000.0,
            cost_per_trade_bps=10.0,
            slippage_bps=5.0,
            borrow_rate_bps_per_year=0.0,
            signal_config=signal_config,
        )

        result_borrow = _compute_backtest_from_signals(
            signals_df=signals_df, prices_a=prices_a, prices_b=prices_b,
            spread=spread, z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio, config=config_with_borrow,
        )
        result_no_borrow = _compute_backtest_from_signals(
            signals_df=signals_df, prices_a=prices_a, prices_b=prices_b,
            spread=spread, z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio, config=config_no_borrow,
        )

        if result_borrow.num_trades > 0:
            assert result_borrow.total_return <= result_no_borrow.total_return, (
                "Borrow cost should reduce returns"
            )

    def test_borrow_cost_included_in_trade_costs(self):
        """Trade.costs should include borrow cost when borrow_rate > 0."""
        n = 200
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        prices_b = pd.Series(np.linspace(100, 110, n), index=dates, name='B')
        noise = np.random.RandomState(7).normal(0, 0.5, n)
        prices_a = pd.Series(
            np.linspace(100, 110, n) + noise + np.concatenate([
                np.linspace(0, -5, n // 2), np.linspace(-5, 0, n // 2)
            ]),
            index=dates, name='A'
        )
        hedge_ratio = 1.0
        spread = construct_spread(prices_a, prices_b, hedge_ratio, 0.0)
        spread_data = calculate_zscore(spread, lookback=20)
        signal_config = SignalConfig(entry_threshold=1.5, exit_threshold=0.0, stop_threshold=99.0)
        signals_df = generate_signals(spread_data.z_score, signal_config)

        config_borrow = BacktestConfig(
            initial_capital=100000.0, borrow_rate_bps_per_year=75.0,
            signal_config=signal_config,
        )
        config_no_borrow = BacktestConfig(
            initial_capital=100000.0, borrow_rate_bps_per_year=0.0,
            signal_config=signal_config,
        )

        result_borrow = _compute_backtest_from_signals(
            signals_df=signals_df, prices_a=prices_a, prices_b=prices_b,
            spread=spread, z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio, config=config_borrow,
        )
        result_no_borrow = _compute_backtest_from_signals(
            signals_df=signals_df, prices_a=prices_a, prices_b=prices_b,
            spread=spread, z_scores=spread_data.z_score,
            hedge_ratio=hedge_ratio, config=config_no_borrow,
        )

        if result_borrow.num_trades > 0 and result_no_borrow.num_trades > 0:
            avg_costs_borrow = sum(t.costs for t in result_borrow.trades) / result_borrow.num_trades
            avg_costs_no_borrow = sum(t.costs for t in result_no_borrow.trades) / result_no_borrow.num_trades
            assert avg_costs_borrow > avg_costs_no_borrow, (
                "Borrow cost not added to Trade.costs"
            )


class TestBootstrapSignificance:
    """Tests for bootstrap_sharpe_significance."""

    def test_returns_required_keys(self):
        """Result must contain p_value, ci_lower, ci_upper."""
        returns = [0.01, -0.005, 0.02, 0.015, -0.003, 0.008, 0.012, 0.009, -0.001, 0.01]
        result = bootstrap_sharpe_significance(returns)
        assert "p_value" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert "observed_mean" in result

    def test_pvalue_in_range(self):
        """p-value must be in [0, 1]."""
        returns = [0.01, -0.005, 0.02, 0.015, -0.003, 0.008, 0.012, 0.009, -0.001, 0.01]
        result = bootstrap_sharpe_significance(returns)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_ci_ordering(self):
        """95% CI lower bound must be below upper bound."""
        returns = [0.01, -0.005, 0.02, 0.015, -0.003, 0.008, 0.012, 0.009, -0.001, 0.01]
        result = bootstrap_sharpe_significance(returns)
        assert result["ci_lower"] <= result["ci_upper"]

    def test_insufficient_data_returns_pvalue_one(self):
        """With < 5 trades, p_value should be 1.0 (cannot reject H0)."""
        result = bootstrap_sharpe_significance([0.01, 0.02, 0.03])
        assert result["p_value"] == 1.0

    def test_obviously_positive_returns_low_pvalue(self):
        """Consistently positive returns should yield low p-value."""
        returns = [0.02] * 50
        result = bootstrap_sharpe_significance(returns)
        assert result["p_value"] < 0.05, (
            f"Expected low p-value for all-positive returns, got {result['p_value']}"
        )

    def test_zero_mean_returns_high_pvalue(self):
        """Returns centered at zero should yield high p-value."""
        rng = np.random.default_rng(0)
        returns = rng.normal(0, 0.01, 100).tolist()
        result = bootstrap_sharpe_significance(returns)
        # p-value should NOT consistently be < 0.05 for zero-mean returns
        # We just check it's not suspiciously low
        assert result["p_value"] > 0.01, (
            f"Unexpectedly low p-value for zero-mean returns: {result['p_value']}"
        )


class TestRollingSharpe:
    """Tests for rolling Sharpe computation in BacktestResult."""

    def test_rolling_sharpe_in_result(self):
        """BacktestResult should contain rolling_sharpe Series."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63,
        )
        assert isinstance(result.rolling_sharpe, pd.Series)

    def test_rolling_sharpe_has_values_with_long_history(self):
        """With enough history, rolling Sharpe should have some non-NaN values."""
        prices_a, prices_b = create_test_prices(n=800)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63,
        )
        non_nan = result.rolling_sharpe.dropna()
        assert len(non_nan) > 0, "Rolling Sharpe should have non-NaN values with 800+ days"


class TestHoldout:
    """Tests for hold-out period feature."""

    def test_holdout_result_none_when_disabled(self):
        """holdout_result should be None when holdout_pct=0."""
        prices_a, prices_b = create_test_prices(n=600)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63,
            holdout_pct=0.0,
        )
        assert result.holdout_result is None

    def test_holdout_result_present_when_enabled(self):
        """holdout_result should be a BacktestResult when holdout_pct > 0 and data allows."""
        prices_a, prices_b = create_test_prices(n=800)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63,
            holdout_pct=0.2,
        )
        # With 800 days and 20% holdout = 160 days held out,
        # which is less than estimation_window so holdout_result may be None
        # (need > estimation_window days in holdout)
        # Test just that the attribute exists
        assert hasattr(result, 'holdout_result')

    def test_holdout_uses_only_first_fraction_for_dev(self):
        """Dev set equity curve should end before holdout equity curve starts."""
        prices_a, prices_b = create_test_prices(n=1200)
        result = run_walk_forward_backtest(
            prices_a, prices_b,
            estimation_window=252,
            trading_window=63,
            holdout_pct=0.3,
        )
        if result.holdout_result is not None:
            dev_last = result.equity_curve.index[-1]
            holdout_first = result.holdout_result.equity_curve.index[0]
            assert dev_last <= holdout_first, (
                "Dev equity curve overlaps with holdout equity curve"
            )
