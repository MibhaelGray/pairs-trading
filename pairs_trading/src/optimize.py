"""Grid search optimization over entry/exit/stop thresholds."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .spread import construct_spread, calculate_zscore
from .signals import SignalConfig, generate_signals
from .backtest import BacktestConfig, BacktestResult, _compute_backtest_from_signals, run_backtest


@dataclass
class OptimizeConfig:
    entry_range: tuple  # (min, max, step) e.g. (1.0, 3.0, 0.25)
    exit_range: tuple   # (min, max, step) e.g. (-0.5, 0.5, 0.25)
    stop_range: tuple    # (min, max, step) e.g. (3.0, 5.0, 0.5)
    min_trades: int = 5  # discard combos with fewer trades


@dataclass
class OptimizeResult:
    results: list       # sorted by sharpe desc; dicts with entry, exit, stop, sharpe, ...
    best: dict          # top result (or empty dict if none valid)
    total_combos: int
    valid_combos: int   # combos that met min_trades filter


def run_optimization(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    intercept: float,
    z_score_lookback: int,
    optimize_config: OptimizeConfig,
    backtest_config: BacktestConfig,
) -> OptimizeResult:
    """Run grid search over entry/exit/stop thresholds.

    Precomputes spread + z-scores once, then loops over threshold combos
    calling only generate_signals + PnL simulation per combo.
    """
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    # Precompute (these don't vary across combos)
    spread = construct_spread(prices_a, prices_b, hedge_ratio, intercept)
    spread_data = calculate_zscore(spread, lookback=z_score_lookback)
    z_scores = spread_data.z_score

    # Build grid
    entry_vals = np.arange(
        optimize_config.entry_range[0],
        optimize_config.entry_range[1] + 1e-9,
        optimize_config.entry_range[2],
    )
    exit_vals = np.arange(
        optimize_config.exit_range[0],
        optimize_config.exit_range[1] + 1e-9,
        optimize_config.exit_range[2],
    )
    stop_vals = np.arange(
        optimize_config.stop_range[0],
        optimize_config.stop_range[1] + 1e-9,
        optimize_config.stop_range[2],
    )

    total_combos = 0
    results = []

    for entry in entry_vals:
        for exit_ in exit_vals:
            for stop in stop_vals:
                # Enforce constraints: entry > exit, stop > entry
                if entry <= exit_ or stop <= entry:
                    continue

                total_combos += 1

                sig_cfg = SignalConfig(
                    entry_threshold=float(entry),
                    exit_threshold=float(exit_),
                    stop_threshold=float(stop),
                )
                signals_df = generate_signals(z_scores, sig_cfg)

                bt = _compute_backtest_from_signals(
                    signals_df=signals_df,
                    prices_a=prices_a,
                    prices_b=prices_b,
                    spread=spread,
                    z_scores=z_scores,
                    hedge_ratio=hedge_ratio,
                    config=BacktestConfig(
                        initial_capital=backtest_config.initial_capital,
                        cost_per_trade_bps=backtest_config.cost_per_trade_bps,
                        slippage_bps=backtest_config.slippage_bps,
                        signal_config=sig_cfg,
                    ),
                )

                if bt.num_trades < optimize_config.min_trades:
                    continue

                results.append({
                    "entry": round(float(entry), 2),
                    "exit": round(float(exit_), 2),
                    "stop": round(float(stop), 2),
                    "sharpe": round(bt.sharpe_ratio, 3),
                    "total_return": round(bt.total_return, 4),
                    "max_dd": round(bt.max_drawdown, 4),
                    "win_rate": round(bt.win_rate, 4),
                    "num_trades": bt.num_trades,
                    "profit_factor": round(bt.profit_factor, 2) if bt.profit_factor < 100 else 999.99,
                })

    # Sort by Sharpe descending
    results.sort(key=lambda r: r["sharpe"], reverse=True)

    return OptimizeResult(
        results=results,
        best=results[0] if results else {},
        total_combos=total_combos,
        valid_combos=len(results),
    )


@dataclass
class OptimizeTrainTestResult:
    train_optimize: OptimizeResult
    test_result: dict          # OOS metrics for best in-sample params
    overfit_warning: bool
    overfit_message: str
    split_date: pd.Timestamp


def run_optimization_train_test(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    intercept: float,
    z_score_lookback: int,
    train_pct: float,
    optimize_config: OptimizeConfig,
    backtest_config: BacktestConfig,
) -> OptimizeTrainTestResult:
    """Run optimization on training data, validate best params on test data.

    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        hedge_ratio: Hedge ratio estimated from training data
        intercept: Intercept estimated from training data
        z_score_lookback: Rolling window for z-score
        train_pct: Fraction of data for training (e.g. 0.70)
        optimize_config: Grid search configuration
        backtest_config: Backtest configuration

    Returns:
        OptimizeTrainTestResult with in-sample optimization and OOS validation.
    """
    prices_a, prices_b = prices_a.align(prices_b, join='inner')

    split_index = int(len(prices_a) * train_pct)
    split_date = prices_a.index[split_index]

    # Split data
    train_a = prices_a.iloc[:split_index]
    train_b = prices_b.iloc[:split_index]

    # Test data with warmup
    warmup_start = max(0, split_index - z_score_lookback)
    test_a = prices_a.iloc[warmup_start:]
    test_b = prices_b.iloc[warmup_start:]

    # Optimize on training data
    train_opt = run_optimization(
        prices_a=train_a,
        prices_b=train_b,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        z_score_lookback=z_score_lookback,
        optimize_config=optimize_config,
        backtest_config=backtest_config,
    )

    # Validate best params on test data
    test_metrics = {}
    overfit_warning = False
    overfit_message = ""

    if train_opt.best:
        best = train_opt.best
        test_signal_config = SignalConfig(
            entry_threshold=best["entry"],
            exit_threshold=best["exit"],
            stop_threshold=best["stop"],
        )
        test_bt_config = BacktestConfig(
            initial_capital=backtest_config.initial_capital,
            cost_per_trade_bps=backtest_config.cost_per_trade_bps,
            slippage_bps=backtest_config.slippage_bps,
            signal_config=test_signal_config,
        )
        test_bt = run_backtest(
            test_a, test_b,
            hedge_ratio, intercept,
            z_score_lookback=z_score_lookback,
            config=test_bt_config,
        )

        test_metrics = {
            "sharpe": round(test_bt.sharpe_ratio, 3),
            "total_return": round(test_bt.total_return, 4),
            "max_dd": round(test_bt.max_drawdown, 4),
            "num_trades": test_bt.num_trades,
        }

        # Overfit detection
        train_sharpe = best["sharpe"]
        test_sharpe = test_bt.sharpe_ratio
        if train_sharpe > 0.5 and test_sharpe <= 0:
            overfit_warning = True
            overfit_message = (
                f"Possible overfitting: optimized in-sample Sharpe {train_sharpe:.2f} "
                f"but out-of-sample Sharpe {test_sharpe:.2f}."
            )
        elif train_sharpe > 0.5 and train_sharpe > 2 * test_sharpe:
            overfit_warning = True
            overfit_message = (
                f"Possible overfitting: optimized in-sample Sharpe {train_sharpe:.2f} is "
                f"more than 2x out-of-sample Sharpe {test_sharpe:.2f}."
            )

    return OptimizeTrainTestResult(
        train_optimize=train_opt,
        test_result=test_metrics,
        overfit_warning=overfit_warning,
        overfit_message=overfit_message,
        split_date=split_date,
    )
