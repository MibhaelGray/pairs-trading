"""Backtesting engine for pairs trading."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .spread import construct_spread, calculate_zscore_lagged
from .signals import Signal, Position, SignalConfig, generate_signals
from .cointegration import test_cointegration
from .utils import calculate_sharpe, calculate_max_drawdown, annualize_return


@dataclass
class BacktestConfig:
    initial_capital: float = 100000.0
    cost_per_trade_bps: float = 10.0        # 10 bps per leg = 20 bps round trip
    slippage_bps: float = 5.0               # 5 bps slippage per leg
    borrow_rate_bps_per_year: float = 75.0  # short borrow cost (~0.75%/year)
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
    costs: float                        # Total costs (commission + slippage + borrow)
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
    rolling_sharpe: pd.Series = field(default_factory=pd.Series)
    bootstrap_pvalue: Optional[float] = None
    bootstrap_ci_lower: Optional[float] = None
    bootstrap_ci_upper: Optional[float] = None
    holdout_result: Optional[object] = None


def bootstrap_sharpe_significance(
    trade_returns: list[float],
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> dict:
    """Bootstrap significance test for positive mean trade return.

    Tests H0: mean trade return = 0 using the centered bootstrap method.
    A low p-value means the strategy has statistically significant positive edge.

    Args:
        trade_returns: Per-trade return percentages (as decimals, e.g. 0.02 = 2%)
        n_bootstrap: Number of bootstrap samples
        random_seed: For reproducibility

    Returns:
        dict with observed_mean, p_value (H0: mean=0), ci_lower, ci_upper
    """
    arr = np.array(trade_returns, dtype=float)
    n = len(arr)

    if n < 5:
        return {
            "observed_mean": 0.0,
            "p_value": 1.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
        }

    obs_mean = float(arr.mean())
    rng = np.random.default_rng(random_seed)

    # 95% CI: resample from empirical distribution
    bootstrap_means = np.array([
        rng.choice(arr, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])

    # Proper p-value for H0: mu = 0
    # Center at 0 (null hypothesis), compute P(null mean >= observed mean)
    centered = arr - obs_mean
    null_means = np.array([
        rng.choice(centered, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    p_value = float((null_means >= obs_mean).mean())

    return {
        "observed_mean": obs_mean,
        "p_value": p_value,
        "ci_lower": float(np.percentile(bootstrap_means, 2.5)),
        "ci_upper": float(np.percentile(bootstrap_means, 97.5)),
    }


def _rolling_sharpe(daily_returns: pd.Series, window: int = 252) -> pd.Series:
    """Compute rolling annualized Sharpe ratio."""
    def _sharpe(arr):
        std = arr.std()
        if std == 0:
            return 0.0
        return arr.mean() / std * np.sqrt(252)
    return daily_returns.rolling(window).apply(_sharpe, raw=True)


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

    # Shares computed at entry for MTM equity (C4)
    shares_a_pos = 0.0
    shares_b_pos = 0.0
    base_value = 0.0

    cost_rate = 2 * (config.cost_per_trade_bps + config.slippage_bps) / 10000

    for i in range(len(signals_df) - 1):
        next_date = signals_df.index[i + 1]
        signal = signals_df['signal'].iloc[i]

        exec_price_a = prices_a.iloc[i + 1]
        exec_price_b = prices_b.iloc[i + 1]
        exec_spread = spread.iloc[i + 1]
        exec_z = z_scores.iloc[i + 1]

        if current_position == Position.FLAT:
            if signal in (Signal.LONG, Signal.SHORT):
                current_position = Position.LONG if signal == Signal.LONG else Position.SHORT
                entry_date = next_date
                entry_z = exec_z
                entry_spread = exec_spread
                entry_price_a = exec_price_a
                entry_price_b = exec_price_b
                position_value -= position_value * cost_rate
                base_value = position_value
                shares_a_pos = base_value / (1 + abs(hedge_ratio)) / entry_price_a
                shares_b_pos = base_value * abs(hedge_ratio) / (1 + abs(hedge_ratio)) / entry_price_b

        elif current_position in (Position.LONG, Position.SHORT):
            if signal in (Signal.EXIT, Signal.STOP):
                exit_date = next_date
                exit_z = exec_z
                exit_spread = exec_spread
                exit_price_a = exec_price_a
                exit_price_b = exec_price_b

                if current_position == Position.LONG:
                    pnl_a = shares_a_pos * (exit_price_a - entry_price_a)
                    pnl_b = -shares_b_pos * (exit_price_b - entry_price_b)
                else:
                    pnl_a = -shares_a_pos * (exit_price_a - entry_price_a)
                    pnl_b = shares_b_pos * (exit_price_b - entry_price_b)

                gross_pnl = pnl_a + pnl_b
                exit_costs = base_value * cost_rate

                # Borrow cost: charged on the short leg for days held
                bars_held = len(prices_a.loc[entry_date:exit_date]) - 1
                if current_position == Position.LONG:
                    short_leg_value = shares_b_pos * entry_price_b
                else:
                    short_leg_value = shares_a_pos * entry_price_a
                borrow_cost = (
                    (bars_held / 252)
                    * (config.borrow_rate_bps_per_year / 10000)
                    * short_leg_value
                )

                net_pnl = gross_pnl - exit_costs - borrow_cost
                position_value = base_value + net_pnl

                trade = Trade(
                    entry_date=entry_date,
                    exit_date=exit_date,
                    direction=current_position.value,
                    entry_z=entry_z if not pd.isna(entry_z) else 0.0,
                    exit_z=exit_z if not pd.isna(exit_z) else 0.0,
                    entry_spread=entry_spread,
                    exit_spread=exit_spread,
                    gross_pnl=gross_pnl,
                    costs=exit_costs + base_value * cost_rate + borrow_cost,
                    net_pnl=net_pnl,
                    return_pct=net_pnl / base_value if base_value > 0 else 0.0,
                    bars_held=bars_held
                )
                trades.append(trade)

                current_position = Position.FLAT
                entry_date = None
                entry_z = None
                entry_spread = None
                entry_price_a = None
                entry_price_b = None

        # C4: Mark-to-market equity during holding periods
        if current_position in (Position.LONG, Position.SHORT):
            if current_position == Position.LONG:
                unrealized = (shares_a_pos * (exec_price_a - entry_price_a)
                              - shares_b_pos * (exec_price_b - entry_price_b))
            else:
                unrealized = (-shares_a_pos * (exec_price_a - entry_price_a)
                              + shares_b_pos * (exec_price_b - entry_price_b))
            equity.append(base_value + unrealized)
        else:
            equity.append(position_value)
        equity_dates.append(next_date)

    # C3: Force-close open positions at boundary
    if current_position != Position.FLAT:
        last_idx = len(signals_df) - 1
        exit_date = signals_df.index[last_idx]
        exit_price_a = prices_a.iloc[last_idx]
        exit_price_b = prices_b.iloc[last_idx]
        exit_spread = spread.iloc[last_idx]
        exit_z = z_scores.iloc[last_idx]

        if current_position == Position.LONG:
            pnl_a = shares_a_pos * (exit_price_a - entry_price_a)
            pnl_b = -shares_b_pos * (exit_price_b - entry_price_b)
        else:
            pnl_a = -shares_a_pos * (exit_price_a - entry_price_a)
            pnl_b = shares_b_pos * (exit_price_b - entry_price_b)

        gross_pnl = pnl_a + pnl_b
        exit_costs = base_value * cost_rate

        bars_held = len(prices_a.loc[entry_date:exit_date]) - 1
        if current_position == Position.LONG:
            short_leg_value = shares_b_pos * entry_price_b
        else:
            short_leg_value = shares_a_pos * entry_price_a
        borrow_cost = (
            (bars_held / 252)
            * (config.borrow_rate_bps_per_year / 10000)
            * short_leg_value
        )

        net_pnl = gross_pnl - exit_costs - borrow_cost
        position_value = base_value + net_pnl

        trade = Trade(
            entry_date=entry_date,
            exit_date=exit_date,
            direction=current_position.value,
            entry_z=entry_z if not pd.isna(entry_z) else 0.0,
            exit_z=exit_z if not pd.isna(exit_z) else 0.0,
            entry_spread=entry_spread,
            exit_spread=exit_spread,
            gross_pnl=gross_pnl,
            costs=exit_costs + base_value * cost_rate + borrow_cost,
            net_pnl=net_pnl,
            return_pct=net_pnl / base_value if base_value > 0 else 0.0,
            bars_held=bars_held
        )
        trades.append(trade)

        # Update final equity point to reflect closed position
        equity[-1] = position_value
        current_position = Position.FLAT

    equity_curve = pd.Series(equity, index=equity_dates, name='equity')
    daily_returns = equity_curve.pct_change().dropna()

    total_return = (equity_curve.iloc[-1] - config.initial_capital) / config.initial_capital
    days = len(equity_curve)
    ann_return = annualize_return(total_return, days)
    sharpe = calculate_sharpe(daily_returns)
    max_dd = calculate_max_drawdown(equity_curve)
    rolling_sh = _rolling_sharpe(daily_returns)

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
        profit_factor=profit_factor,
        rolling_sharpe=rolling_sh,
    )


def _run_walk_forward(
    prices_a: pd.Series,
    prices_b: pd.Series,
    estimation_window: int,
    trading_window: int,
    config: BacktestConfig,
    max_half_life: float,
    max_p_value: float,
) -> BacktestResult:
    """Inner walk-forward loop (shared by dev set and holdout)."""
    all_trades = []
    equity_values = [config.initial_capital]
    equity_dates = [prices_a.index[0]]

    current_capital = config.initial_capital

    # Shrink estimation window if data is too short to allow any trading
    min_estimation = 63
    while estimation_window >= len(prices_a) and estimation_window > min_estimation:
        estimation_window = estimation_window // 2

    i = estimation_window
    while i < len(prices_a):
        # --- Train on trailing estimation_window ---
        est_start = i - estimation_window
        train_a = prices_a.iloc[est_start:i]
        train_b = prices_b.iloc[est_start:i]

        try:
            coint_result = test_cointegration(train_a, train_b)
        except Exception:
            i += trading_window
            continue

        # Guard rails: skip if not cointegrated or half-life out of range
        if coint_result.p_value > max_p_value:
            i += trading_window
            continue
        if coint_result.half_life < 1 or coint_result.half_life > max_half_life:
            i += trading_window
            continue

        # --- Adaptive window sizing based on half-life ---
        hl = coint_result.half_life
        if hl < 10:
            adaptive_window = max(5, round(hl * 2.5))
        elif hl <= 25:
            adaptive_window = trading_window
        else:
            adaptive_window = min(63, round(hl * 1.5))

        # --- Spread with frozen beta over full train+test range ---
        trade_end = min(i + adaptive_window, len(prices_a))
        full_a = prices_a.iloc[est_start:trade_end]
        full_b = prices_b.iloc[est_start:trade_end]

        full_spread = construct_spread(
            full_a, full_b,
            coint_result.hedge_ratio, coint_result.intercept,
        )

        # Lagged rolling z-scores (training window provides warmup)
        spread_data = calculate_zscore_lagged(full_spread, lookback=estimation_window)

        # Extract test window only
        test_spread = full_spread.iloc[estimation_window:]
        test_z = spread_data.z_score.iloc[estimation_window:]
        test_a = prices_a.iloc[i:trade_end]
        test_b = prices_b.iloc[i:trade_end]

        if len(test_a) < 2 or test_z.isna().all():
            i += adaptive_window
            continue

        signals_df = generate_signals(test_z, config.signal_config)

        period_config = BacktestConfig(
            initial_capital=current_capital,
            cost_per_trade_bps=config.cost_per_trade_bps,
            slippage_bps=config.slippage_bps,
            borrow_rate_bps_per_year=config.borrow_rate_bps_per_year,
            signal_config=config.signal_config,
        )

        period_result = _compute_backtest_from_signals(
            signals_df=signals_df,
            prices_a=test_a,
            prices_b=test_b,
            spread=test_spread,
            z_scores=test_z,
            hedge_ratio=coint_result.hedge_ratio,
            config=period_config,
        )

        all_trades.extend(period_result.trades)

        for date, val in period_result.equity_curve.items():
            equity_values.append(val)
            equity_dates.append(date)

        current_capital = period_result.equity_curve.iloc[-1]
        i += adaptive_window

    # Build final equity curve
    equity_curve = pd.Series(equity_values, index=equity_dates, name='equity')
    equity_curve = equity_curve[~equity_curve.index.duplicated(keep='last')]

    daily_returns = equity_curve.pct_change().dropna()

    total_return = (equity_curve.iloc[-1] - config.initial_capital) / config.initial_capital
    days = len(equity_curve)
    ann_return = annualize_return(total_return, days)
    sharpe = calculate_sharpe(daily_returns)
    max_dd = calculate_max_drawdown(equity_curve)
    rolling_sh = _rolling_sharpe(daily_returns)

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

    # Bootstrap significance test (requires >= 5 trades)
    if num_trades >= 5:
        bs = bootstrap_sharpe_significance([t.return_pct for t in all_trades])
        bootstrap_pvalue = bs["p_value"]
        bootstrap_ci_lower = bs["ci_lower"]
        bootstrap_ci_upper = bs["ci_upper"]
    else:
        bootstrap_pvalue = None
        bootstrap_ci_lower = None
        bootstrap_ci_upper = None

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
        profit_factor=profit_factor,
        rolling_sharpe=rolling_sh,
        bootstrap_pvalue=bootstrap_pvalue,
        bootstrap_ci_lower=bootstrap_ci_lower,
        bootstrap_ci_upper=bootstrap_ci_upper,
    )


def run_walk_forward_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    estimation_window: int = 252,
    trading_window: int = 21,
    config: BacktestConfig = BacktestConfig(),
    max_half_life: float = 50.0,
    max_p_value: float = 0.05,
    holdout_pct: float = 0.0,
) -> BacktestResult:
    """
    Run walk-forward backtest with frozen beta and rolling mu/sigma.

    At each step the training window estimates hedge ratio and intercept
    (frozen for the test window).  Spread mu and sigma are computed via a
    lagged rolling window (lookback = estimation_window, shifted by 1 day)
    so that z_t uses only data up to t-1.  The training window provides
    warmup so the first test day has a valid z-score.

    The test-window length adapts to the estimated half-life:
        half_life <  10  →  round(half_life * 2.5), min 5
        half_life 10-25  →  trading_window (default 21)
        half_life 26-50  →  round(half_life * 1.5), max 63

    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        estimation_window: Days for cointegration estimation
        trading_window: Default days to trade before re-estimation
        config: Backtest configuration
        max_half_life: Skip periods whose half-life exceeds this
        max_p_value: Cointegration p-value threshold (default 0.05)
        holdout_pct: Fraction of data reserved as held-out test set (0=off).
            When > 0, walk-forward runs on the first (1 - holdout_pct) of data
            only; the held-out segment is evaluated separately and stored in
            BacktestResult.holdout_result.

    Returns:
        BacktestResult for the development set.  If holdout_pct > 0,
        BacktestResult.holdout_result contains results for the held-out period.
    """
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    # --- Hold-out split ---
    if holdout_pct > 0.0:
        split_idx = int(len(prices_a) * (1.0 - holdout_pct))
        dev_a = prices_a.iloc[:split_idx]
        dev_b = prices_b.iloc[:split_idx]
        hold_a = prices_a.iloc[split_idx:]
        hold_b = prices_b.iloc[split_idx:]
    else:
        dev_a = prices_a
        dev_b = prices_b
        hold_a = None
        hold_b = None

    dev_result = _run_walk_forward(
        dev_a, dev_b, estimation_window, trading_window,
        config, max_half_life, max_p_value,
    )

    # Holdout: only attempt if enough data for at least one estimation window
    if hold_a is not None and len(hold_a) > estimation_window:
        holdout_result = _run_walk_forward(
            hold_a, hold_b, estimation_window, trading_window,
            config, max_half_life, max_p_value,
        )
    else:
        holdout_result = None

    dev_result.holdout_result = holdout_result
    return dev_result
