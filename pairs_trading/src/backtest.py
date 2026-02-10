"""Backtesting engine for pairs trading."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .spread import construct_spread, calculate_zscore
from .signals import Signal, Position, SignalConfig, generate_signals
from .cointegration import test_cointegration, CointegrationResult
from .utils import calculate_sharpe, calculate_max_drawdown, annualize_return


@dataclass
class BacktestConfig:
    initial_capital: float = 100000.0
    cost_per_trade_bps: float = 10.0    # 10 bps per leg = 20 bps round trip
    slippage_bps: float = 5.0           # 5 bps slippage per leg
    signal_config: SignalConfig = field(default_factory=SignalConfig)


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: str                      # "LONG" or "SHORT"
    entry_z: float
    exit_z: float
    entry_spread: float
    exit_spread: float
    gross_pnl: float                    # Before costs
    costs: float                        # Total costs
    net_pnl: float                      # After costs
    return_pct: float                   # Net return as percentage
    bars_held: int                      # Days in trade


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series             # Daily equity
    daily_returns: pd.Series            # Daily returns
    total_return: float                 # Total return percentage
    annualized_return: float
    sharpe_ratio: float                 # Annualized, assumes 0 risk-free rate
    max_drawdown: float                 # Maximum drawdown percentage
    win_rate: float                     # Percentage of winning trades
    avg_trade_return: float             # Average return per trade
    avg_bars_held: float                # Average holding period
    num_trades: int
    profit_factor: float                # Gross wins / gross losses


def _compute_backtest_from_signals(
    signals_df: pd.DataFrame,
    prices_a: pd.Series,
    prices_b: pd.Series,
    spread: pd.Series,
    z_scores: pd.Series,
    hedge_ratio: float,
    config: BacktestConfig,
) -> BacktestResult:
    """
    Run PnL simulation from pre-computed signals.

    This is the inner engine shared by run_backtest() and the optimizer.
    Signals are assumed already aligned with prices_a / prices_b.

    Args:
        signals_df: DataFrame from generate_signals (must share index with prices)
        prices_a: Price series for asset A (aligned)
        prices_b: Price series for asset B (aligned)
        spread: Pre-computed spread series (aligned)
        z_scores: Pre-computed z-score series (aligned)
        hedge_ratio: beta from cointegration
        config: Backtest configuration

    Returns:
        BacktestResult with all statistics and trade list.
    """
    trades = []
    equity = [config.initial_capital]
    equity_dates = [prices_a.index[0]]

    current_position = Position.FLAT
    entry_date = None
    entry_z = None
    entry_spread = None
    entry_price_a = None
    entry_price_b = None
    position_value = config.initial_capital

    cost_rate = 2 * (config.cost_per_trade_bps + config.slippage_bps) / 10000

    for i in range(len(signals_df) - 1):
        next_date = signals_df.index[i + 1]
        signal = signals_df['signal'].iloc[i]

        exec_price_a = prices_a.iloc[i + 1]
        exec_price_b = prices_b.iloc[i + 1]
        exec_spread = spread.iloc[i + 1]
        exec_z = z_scores.iloc[i + 1]

        if current_position == Position.FLAT:
            if signal == Signal.LONG:
                current_position = Position.LONG
                entry_date = next_date
                entry_z = exec_z
                entry_spread = exec_spread
                entry_price_a = exec_price_a
                entry_price_b = exec_price_b
                position_value -= position_value * cost_rate

            elif signal == Signal.SHORT:
                current_position = Position.SHORT
                entry_date = next_date
                entry_z = exec_z
                entry_spread = exec_spread
                entry_price_a = exec_price_a
                entry_price_b = exec_price_b
                position_value -= position_value * cost_rate

        elif current_position in (Position.LONG, Position.SHORT):
            if signal in (Signal.EXIT, Signal.STOP):
                exit_date = next_date
                exit_z = exec_z
                exit_spread = exec_spread
                exit_price_a = exec_price_a
                exit_price_b = exec_price_b

                notional = position_value
                shares_a = notional / (1 + abs(hedge_ratio)) / entry_price_a
                shares_b = notional * abs(hedge_ratio) / (1 + abs(hedge_ratio)) / entry_price_b

                if current_position == Position.LONG:
                    pnl_a = shares_a * (exit_price_a - entry_price_a)
                    pnl_b = -shares_b * (exit_price_b - entry_price_b)
                else:
                    pnl_a = -shares_a * (exit_price_a - entry_price_a)
                    pnl_b = shares_b * (exit_price_b - entry_price_b)

                gross_pnl = pnl_a + pnl_b
                exit_costs = position_value * cost_rate
                net_pnl = gross_pnl - exit_costs

                position_value += net_pnl

                bars_held = len(prices_a.loc[entry_date:exit_date]) - 1
                trade = Trade(
                    entry_date=entry_date,
                    exit_date=exit_date,
                    direction=current_position.value,
                    entry_z=entry_z if not pd.isna(entry_z) else 0.0,
                    exit_z=exit_z if not pd.isna(exit_z) else 0.0,
                    entry_spread=entry_spread,
                    exit_spread=exit_spread,
                    gross_pnl=gross_pnl,
                    costs=exit_costs + notional * cost_rate,
                    net_pnl=net_pnl,
                    return_pct=net_pnl / notional if notional > 0 else 0.0,
                    bars_held=bars_held
                )
                trades.append(trade)

                current_position = Position.FLAT
                entry_date = None
                entry_z = None
                entry_spread = None
                entry_price_a = None
                entry_price_b = None

        equity.append(position_value)
        equity_dates.append(next_date)

    equity_curve = pd.Series(equity, index=equity_dates, name='equity')
    daily_returns = equity_curve.pct_change().dropna()

    total_return = (equity_curve.iloc[-1] - config.initial_capital) / config.initial_capital
    days = len(equity_curve)
    ann_return = annualize_return(total_return, days)
    sharpe = calculate_sharpe(daily_returns)
    max_dd = calculate_max_drawdown(equity_curve)

    num_trades = len(trades)
    if num_trades > 0:
        win_trades = [t for t in trades if t.net_pnl > 0]
        lose_trades = [t for t in trades if t.net_pnl <= 0]
        win_rate = len(win_trades) / num_trades
        avg_trade_return = sum(t.return_pct for t in trades) / num_trades
        avg_bars_held = sum(t.bars_held for t in trades) / num_trades

        gross_wins = sum(t.gross_pnl for t in win_trades) if win_trades else 0
        gross_losses = abs(sum(t.gross_pnl for t in lose_trades)) if lose_trades else 0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float('inf')
    else:
        win_rate = 0.0
        avg_trade_return = 0.0
        avg_bars_held = 0.0
        profit_factor = 0.0

    return BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        daily_returns=daily_returns,
        total_return=total_return,
        annualized_return=ann_return,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_trade_return=avg_trade_return,
        avg_bars_held=avg_bars_held,
        num_trades=num_trades,
        profit_factor=profit_factor
    )


def run_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    intercept: float,
    z_score_lookback: int = 20,
    config: BacktestConfig = BacktestConfig()
) -> BacktestResult:
    """
    Run a backtest on the pair.

    Thin wrapper: computes spread/z-scores/signals then delegates
    to _compute_backtest_from_signals().
    """
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    spread = construct_spread(prices_a, prices_b, hedge_ratio, intercept)
    spread_data = calculate_zscore(spread, lookback=z_score_lookback)
    signals_df = generate_signals(spread_data.z_score, config.signal_config)

    return _compute_backtest_from_signals(
        signals_df=signals_df,
        prices_a=prices_a,
        prices_b=prices_b,
        spread=spread,
        z_scores=spread_data.z_score,
        hedge_ratio=hedge_ratio,
        config=config,
    )


def run_walk_forward_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    estimation_window: int = 252,
    trading_window: int = 63,           # ~3 months
    z_score_lookback: int = 20,
    config: BacktestConfig = BacktestConfig()
) -> BacktestResult:
    """
    Run walk-forward backtest with periodic re-estimation.

    Methodology:
        1. At each rebalance point:
            a. Use trailing `estimation_window` days for cointegration test
            b. If not cointegrated (p > 0.05), skip this period
            c. If cointegrated, use estimated hedge ratio for next period
        2. Trade for `trading_window` days using that hedge ratio
        3. Move forward and repeat

    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        estimation_window: Days for cointegration estimation
        trading_window: Days to trade before re-estimation
        z_score_lookback: Rolling window for z-score
        config: Backtest configuration

    Returns:
        BacktestResult aggregated across all periods.
    """
    # Align prices
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    all_trades = []
    equity_values = [config.initial_capital]
    equity_dates = [prices_a.index[0]]

    current_capital = config.initial_capital
    cost_rate = 2 * (config.cost_per_trade_bps + config.slippage_bps) / 10000

    # Walk forward through the data
    start_idx = estimation_window + z_score_lookback

    i = start_idx
    while i < len(prices_a):
        # Estimation window
        est_start = i - estimation_window - z_score_lookback
        est_end = i - z_score_lookback

        est_prices_a = prices_a.iloc[est_start:est_end]
        est_prices_b = prices_b.iloc[est_start:est_end]

        # Test cointegration
        try:
            coint_result = test_cointegration(est_prices_a, est_prices_b)
        except Exception:
            # Skip this period
            i += trading_window
            continue

        if not coint_result.is_cointegrated:
            # Skip this period - no trading
            # Still track equity (flat)
            trade_end = min(i + trading_window, len(prices_a))
            for j in range(i, trade_end):
                equity_values.append(current_capital)
                equity_dates.append(prices_a.index[j])
            i += trading_window
            continue

        # Trade for trading_window days
        trade_start = i
        trade_end = min(i + trading_window, len(prices_a))

        # Need some lookback for z-score calculation
        lookback_start = max(0, trade_start - z_score_lookback)
        trade_prices_a = prices_a.iloc[lookback_start:trade_end]
        trade_prices_b = prices_b.iloc[lookback_start:trade_end]

        # Run backtest for this period
        period_config = BacktestConfig(
            initial_capital=current_capital,
            cost_per_trade_bps=config.cost_per_trade_bps,
            slippage_bps=config.slippage_bps,
            signal_config=config.signal_config
        )

        period_result = run_backtest(
            trade_prices_a,
            trade_prices_b,
            coint_result.hedge_ratio,
            coint_result.intercept,
            z_score_lookback,
            period_config
        )

        # Collect trades
        all_trades.extend(period_result.trades)

        # Update equity curve (take only the trading window portion)
        # Skip the lookback portion of the equity curve
        period_equity = period_result.equity_curve.iloc[z_score_lookback:]
        for date, val in period_equity.items():
            equity_values.append(val)
            equity_dates.append(date)

        # Update capital
        current_capital = period_result.equity_curve.iloc[-1]

        i += trading_window

    # Build final equity curve
    equity_curve = pd.Series(equity_values, index=equity_dates, name='equity')

    # Remove duplicates (keep last)
    equity_curve = equity_curve[~equity_curve.index.duplicated(keep='last')]

    # Calculate daily returns
    daily_returns = equity_curve.pct_change().dropna()

    # Calculate statistics
    total_return = (equity_curve.iloc[-1] - config.initial_capital) / config.initial_capital
    days = len(equity_curve)
    ann_return = annualize_return(total_return, days)
    sharpe = calculate_sharpe(daily_returns)
    max_dd = calculate_max_drawdown(equity_curve)

    # Trade statistics
    num_trades = len(all_trades)
    if num_trades > 0:
        win_trades = [t for t in all_trades if t.net_pnl > 0]
        lose_trades = [t for t in all_trades if t.net_pnl <= 0]
        win_rate = len(win_trades) / num_trades
        avg_trade_return = sum(t.return_pct for t in all_trades) / num_trades
        avg_bars_held = sum(t.bars_held for t in all_trades) / num_trades

        gross_wins = sum(t.gross_pnl for t in win_trades) if win_trades else 0
        gross_losses = abs(sum(t.gross_pnl for t in lose_trades)) if lose_trades else 0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float('inf')
    else:
        win_rate = 0.0
        avg_trade_return = 0.0
        avg_bars_held = 0.0
        profit_factor = 0.0

    return BacktestResult(
        trades=all_trades,
        equity_curve=equity_curve,
        daily_returns=daily_returns,
        total_return=total_return,
        annualized_return=ann_return,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_trade_return=avg_trade_return,
        avg_bars_held=avg_bars_held,
        num_trades=num_trades,
        profit_factor=profit_factor
    )


@dataclass
class TrainTestResult:
    train_result: BacktestResult
    test_result: BacktestResult
    split_date: pd.Timestamp
    split_index: int
    train_coint: CointegrationResult
    overfit_warning: bool
    overfit_message: str


def run_train_test_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    train_pct: float,
    z_score_lookback: int = 20,
    config: BacktestConfig = BacktestConfig(),
) -> TrainTestResult:
    """
    Run backtest with train/test split for out-of-sample validation.

    Cointegration and hedge ratio are estimated on training data only,
    then backtested on both periods separately.

    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        train_pct: Fraction of data for training (e.g. 0.70)
        z_score_lookback: Rolling window for z-score
        config: Backtest configuration

    Returns:
        TrainTestResult with train and test BacktestResults.
    """
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    split_index = int(len(prices_a) * train_pct)
    split_date = prices_a.index[split_index]

    # Split data
    train_a = prices_a.iloc[:split_index]
    train_b = prices_b.iloc[:split_index]

    # Test data: prepend z_score_lookback bars from training for warmup
    warmup_start = max(0, split_index - z_score_lookback)
    test_a = prices_a.iloc[warmup_start:]
    test_b = prices_b.iloc[warmup_start:]

    # Estimate cointegration on training data only
    train_coint = test_cointegration(train_a, train_b)

    # Backtest training period
    train_result = run_backtest(
        train_a, train_b,
        train_coint.hedge_ratio,
        train_coint.intercept,
        z_score_lookback=z_score_lookback,
        config=config,
    )

    # Backtest test period (with warmup) using training-estimated parameters
    test_config = BacktestConfig(
        initial_capital=config.initial_capital,
        cost_per_trade_bps=config.cost_per_trade_bps,
        slippage_bps=config.slippage_bps,
        signal_config=config.signal_config,
    )
    test_result = run_backtest(
        test_a, test_b,
        train_coint.hedge_ratio,
        train_coint.intercept,
        z_score_lookback=z_score_lookback,
        config=test_config,
    )

    # Overfit detection
    overfit_warning = False
    overfit_message = ""
    train_sharpe = train_result.sharpe_ratio
    test_sharpe = test_result.sharpe_ratio

    if train_sharpe > 0.5 and test_sharpe <= 0:
        overfit_warning = True
        overfit_message = (
            f"Possible overfitting: in-sample Sharpe {train_sharpe:.2f} "
            f"but out-of-sample Sharpe {test_sharpe:.2f}."
        )
    elif train_sharpe > 0.5 and train_sharpe > 2 * test_sharpe:
        overfit_warning = True
        overfit_message = (
            f"Possible overfitting: in-sample Sharpe {train_sharpe:.2f} is "
            f"more than 2x out-of-sample Sharpe {test_sharpe:.2f}."
        )

    return TrainTestResult(
        train_result=train_result,
        test_result=test_result,
        split_date=split_date,
        split_index=split_index,
        train_coint=train_coint,
        overfit_warning=overfit_warning,
        overfit_message=overfit_message,
    )
