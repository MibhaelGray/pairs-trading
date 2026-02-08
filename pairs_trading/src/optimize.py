"""Grid search optimization over entry/exit/stop thresholds."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .spread import construct_spread, calculate_zscore
from .signals import SignalConfig, generate_signals
from .backtest import BacktestConfig, _compute_backtest_from_signals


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
