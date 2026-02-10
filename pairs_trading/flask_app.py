"""Pairs Trading Research Tool - Flask Application."""

import json
import math
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from src.data import fetch_pair_prices, validate_data
from src.cointegration import test_cointegration, rolling_cointegration
from src.spread import construct_spread, calculate_zscore, get_current_state
from src.signals import SignalConfig, Signal, generate_signals
from src.health import HealthConfig, check_health, create_health_dashboard_data
from src.backtest import BacktestConfig, run_backtest, run_train_test_backtest
from src.optimize import OptimizeConfig, run_optimization, run_optimization_train_test
from src.screening import SECTOR_UNIVERSES, fetch_universe_prices, screen_pairs
from src.utils import format_percentage

app = Flask(__name__)

# Module-level state — single-user research tool
_state = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val):
    """Convert value to JSON-safe float (NaN/Inf → None)."""
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _series_to_json(s: pd.Series) -> str:
    """Serialize a pandas Series to JSON {dates, values}."""
    dates = [d.isoformat() for d in s.index]
    values = [_safe_float(v) for v in s.values]
    return json.dumps({"dates": dates, "values": values})


def _get_form_params():
    """Extract form parameters from POST request."""
    return {
        "ticker_a": request.form.get("ticker_a", "PLD").upper(),
        "ticker_b": request.form.get("ticker_b", "REXR").upper(),
        "start_date": request.form.get("start_date", ""),
        "end_date": request.form.get("end_date", ""),
        "z_lookback": int(request.form.get("z_lookback", 20)),
        "entry_threshold": float(request.form.get("entry_threshold", 2.0)),
        "exit_threshold": float(request.form.get("exit_threshold", 0.0)),
        "stop_threshold": float(request.form.get("stop_threshold", 4.0)),
        "cost_bps": float(request.form.get("cost_bps", 10.0)),
        "slippage_bps": float(request.form.get("slippage_bps", 5.0)),
        "initial_capital": int(request.form.get("initial_capital", 100000)),
        "train_pct": int(request.form.get("train_pct", 0)),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    end = datetime.now()
    start = end - timedelta(days=3 * 365)
    return render_template(
        "base.html",
        default_start=start.strftime("%Y-%m-%d"),
        default_end=end.strftime("%Y-%m-%d"),
    )


@app.route("/load-data", methods=["POST"])
def load_data():
    try:
        params = _get_form_params()
        prices = fetch_pair_prices(
            params["ticker_a"],
            params["ticker_b"],
            params["start_date"],
            params["end_date"],
        )
        validate_data(prices, min_observations=252)
        _state["prices"] = prices
        _state["ticker_a"] = params["ticker_a"]
        _state["ticker_b"] = params["ticker_b"]
        _state["params"] = params
        # Clear previous analysis
        _state.pop("analysis", None)
        return render_template(
            "partials/data_status.html",
            success=True,
            message=f"Loaded {len(prices)} observations for {params['ticker_a']}/{params['ticker_b']}",
        )
    except ValueError as e:
        return render_template(
            "partials/data_status.html", success=False, message=str(e)
        )
    except Exception as e:
        return render_template(
            "partials/data_status.html",
            success=False,
            message=f"Unexpected error: {e}",
        )


@app.route("/run-analysis", methods=["POST"])
def run_analysis():
    if "prices" not in _state:
        return render_template(
            "partials/empty_state.html",
            error="Load data first before running analysis.",
        )

    try:
        params = _get_form_params()
        # Update stored params
        _state["params"] = params

        prices = _state["prices"]
        ticker_a = _state["ticker_a"]
        ticker_b = _state["ticker_b"]

        # --- Pipeline (mirrors app_streamlit.py lines 278-322) ---
        coint_result = test_cointegration(prices[ticker_a], prices[ticker_b])

        spread = construct_spread(
            prices[ticker_a],
            prices[ticker_b],
            coint_result.hedge_ratio,
            coint_result.intercept,
        )
        spread_data = calculate_zscore(spread, lookback=params["z_lookback"])

        signal_config = SignalConfig(
            entry_threshold=params["entry_threshold"],
            exit_threshold=params["exit_threshold"],
            stop_threshold=params["stop_threshold"],
        )
        signals_df = generate_signals(spread_data.z_score, signal_config)

        rolling_coint = rolling_cointegration(
            prices[ticker_a], prices[ticker_b], window=252, step=21
        )

        health_config = HealthConfig()
        health_data = create_health_dashboard_data(rolling_coint, health_config)
        current_health = check_health(coint_result, config=health_config)

        backtest_config = BacktestConfig(
            initial_capital=float(params["initial_capital"]),
            cost_per_trade_bps=params["cost_bps"],
            slippage_bps=params["slippage_bps"],
            signal_config=signal_config,
        )
        backtest_result = run_backtest(
            prices[ticker_a],
            prices[ticker_b],
            coint_result.hedge_ratio,
            coint_result.intercept,
            z_score_lookback=params["z_lookback"],
            config=backtest_config,
        )

        # Train/test split (optional)
        train_test_result = None
        train_pct = params["train_pct"]
        if train_pct > 0:
            train_test_result = run_train_test_backtest(
                prices[ticker_a],
                prices[ticker_b],
                train_pct=train_pct / 100.0,
                z_score_lookback=params["z_lookback"],
                config=backtest_config,
            )

        # Store everything
        _state["analysis"] = {
            "coint_result": coint_result,
            "spread_data": spread_data,
            "signals_df": signals_df,
            "rolling_coint": rolling_coint,
            "health_data": health_data,
            "current_health": current_health,
            "backtest_result": backtest_result,
            "signal_config": signal_config,
            "train_test_result": train_test_result,
        }

        # Render results with analysis tab as default
        return _render_results_with_tab("analysis")

    except Exception as e:
        traceback.print_exc()
        return render_template(
            "partials/empty_state.html",
            error=f"Analysis failed: {e}",
        )


@app.route("/run-optimize", methods=["POST"])
def run_optimize():
    if "analysis" not in _state:
        return "<p>Run analysis first before optimizing.</p>"

    try:
        a = _state["analysis"]
        params = _state["params"]
        coint = a["coint_result"]
        prices = _state["prices"]
        ticker_a = _state["ticker_a"]
        ticker_b = _state["ticker_b"]

        opt_cfg = OptimizeConfig(
            entry_range=(
                float(request.form.get("entry_min", 1.0)),
                float(request.form.get("entry_max", 3.0)),
                float(request.form.get("entry_step", 0.25)),
            ),
            exit_range=(
                float(request.form.get("exit_min", -0.5)),
                float(request.form.get("exit_max", 0.5)),
                float(request.form.get("exit_step", 0.25)),
            ),
            stop_range=(
                float(request.form.get("stop_min", 3.0)),
                float(request.form.get("stop_max", 5.0)),
                float(request.form.get("stop_step", 0.5)),
            ),
            min_trades=int(request.form.get("min_trades", 5)),
        )

        bt_cfg = BacktestConfig(
            initial_capital=float(params["initial_capital"]),
            cost_per_trade_bps=params["cost_bps"],
            slippage_bps=params["slippage_bps"],
        )

        train_pct = params.get("train_pct", 0)

        if train_pct > 0:
            # Re-estimate cointegration on training data for optimization
            split_index = int(len(prices) * train_pct / 100.0)
            train_a = prices[ticker_a].iloc[:split_index]
            train_b = prices[ticker_b].iloc[:split_index]
            train_coint = test_cointegration(train_a, train_b)

            oos_result = run_optimization_train_test(
                prices_a=prices[ticker_a],
                prices_b=prices[ticker_b],
                hedge_ratio=train_coint.hedge_ratio,
                intercept=train_coint.intercept,
                z_score_lookback=params["z_lookback"],
                train_pct=train_pct / 100.0,
                optimize_config=opt_cfg,
                backtest_config=bt_cfg,
            )

            _state["optimize"] = oos_result.train_optimize

            return render_template(
                "partials/_optimize_results.html",
                opt_result=oos_result.train_optimize,
                oos_metrics=oos_result.test_result if oos_result.test_result else None,
                oos_overfit_warning=oos_result.overfit_warning,
                oos_overfit_message=oos_result.overfit_message,
                oos_split_date=oos_result.split_date.strftime("%Y-%m-%d"),
            )
        else:
            opt_result = run_optimization(
                prices_a=prices[ticker_a],
                prices_b=prices[ticker_b],
                hedge_ratio=coint.hedge_ratio,
                intercept=coint.intercept,
                z_score_lookback=params["z_lookback"],
                optimize_config=opt_cfg,
                backtest_config=bt_cfg,
            )

            _state["optimize"] = opt_result

            return render_template(
                "partials/_optimize_results.html",
                opt_result=opt_result,
            )

    except Exception as e:
        traceback.print_exc()
        return f'<div class="no-data">Optimization failed: {e}</div>'


@app.route("/run-screen", methods=["POST"])
def run_screen():
    try:
        params = _get_form_params()

        # Get tickers from screen form or sidebar
        raw_tickers = request.form.get("screen_tickers", "")
        if not raw_tickers.strip():
            return render_template(
                "partials/tab_screen.html",
                sectors=SECTOR_UNIVERSES,
                result=None,
                screen_tickers="",
            )

        # Parse and deduplicate tickers
        tickers = list(dict.fromkeys(
            t.strip().upper() for t in raw_tickers.split(",") if t.strip()
        ))

        if len(tickers) < 2:
            return f'<div class="no-data">Need at least 2 tickers to screen pairs.</div>'
        if len(tickers) > 30:
            return f'<div class="no-data">Maximum 30 tickers allowed (got {len(tickers)}).</div>'

        significance = float(request.form.get("screen_significance", 0.05))

        # Fetch prices
        prices, failed = fetch_universe_prices(
            tickers, params["start_date"], params["end_date"]
        )

        # Screen pairs
        screening_result = screen_pairs(prices, significance_level=significance)
        screening_result.failed_tickers = failed

        # Cache for load-from-screen
        _state["screen"] = {
            "prices": prices,
            "result": screening_result,
        }

        return render_template(
            "partials/tab_screen.html",
            sectors=SECTOR_UNIVERSES,
            result=screening_result,
            screen_tickers=raw_tickers,
        )

    except Exception as e:
        traceback.print_exc()
        return f'<div class="no-data">Screening failed: {e}</div>'


@app.route("/load-from-screen", methods=["POST"])
def load_from_screen():
    try:
        ticker_a = request.form.get("screen_a", "").upper()
        ticker_b = request.form.get("screen_b", "").upper()

        if not ticker_a or not ticker_b:
            return render_template(
                "partials/data_status.html", success=False, message="Missing ticker pair."
            )

        # Use cached screening prices (no re-download)
        screen = _state.get("screen")
        if screen and ticker_a in screen["prices"].columns and ticker_b in screen["prices"].columns:
            prices = screen["prices"][[ticker_a, ticker_b]].dropna()
        else:
            # Fallback: fetch fresh
            params = _get_form_params()
            prices = fetch_pair_prices(ticker_a, ticker_b, params["start_date"], params["end_date"])

        validate_data(prices, min_observations=252)
        _state["prices"] = prices
        _state["ticker_a"] = ticker_a
        _state["ticker_b"] = ticker_b
        _state["params"] = _get_form_params()
        _state.pop("analysis", None)

        # Return data status + script to update sidebar inputs
        status_html = render_template(
            "partials/data_status.html",
            success=True,
            message=f"Loaded {len(prices)} observations for {ticker_a}/{ticker_b}",
        )
        script = (
            f'<script>'
            f'document.getElementById("ticker_a").value = "{ticker_a}";'
            f'document.getElementById("ticker_b").value = "{ticker_b}";'
            f'</script>'
        )
        return status_html + script

    except Exception as e:
        traceback.print_exc()
        return render_template(
            "partials/data_status.html",
            success=False,
            message=f"Failed to load pair: {e}",
        )


@app.route("/tab/<name>")
def tab(name):
    if "analysis" not in _state:
        return "<p>Run analysis first.</p>"
    return _render_tab(name)


# ---------------------------------------------------------------------------
# Tab rendering helpers
# ---------------------------------------------------------------------------

def _render_results_with_tab(tab_name):
    """Render the full results shell with the given tab active."""
    tab_html = _render_tab(tab_name)
    return render_template(
        "partials/results.html",
        active_tab=tab_name,
        tab_content=tab_html,
    )


def _render_tab(name):
    """Render a single tab partial with its chart data."""
    a = _state["analysis"]
    ticker_a = _state["ticker_a"]
    ticker_b = _state["ticker_b"]
    prices = _state["prices"]

    if name == "analysis":
        return _render_analysis_tab(a, prices, ticker_a, ticker_b)
    elif name == "backtest":
        return _render_backtest_tab(a)
    elif name == "health":
        return _render_health_tab(a)
    elif name == "optimize":
        return _render_optimize_tab()
    return "<p>Unknown tab.</p>"


def _render_analysis_tab(a, prices, ticker_a, ticker_b):
    coint = a["coint_result"]
    spread_data = a["spread_data"]
    signals_df = a["signals_df"]
    signal_config = a["signal_config"]

    # Metrics
    current = get_current_state(spread_data)
    z = current["z_score"]
    z_str = f"{z:.2f}" if not pd.isna(z) else "N/A"
    hl = f"{coint.half_life:.1f}d" if coint.half_life < 1000 else "N/A"

    metrics = {
        "status": "Cointegrated" if coint.is_cointegrated else "Not Cointegrated",
        "p_value": f"{coint.p_value:.4f}",
        "hedge_ratio": f"{coint.hedge_ratio:.3f}",
        "half_life": hl,
        "current_z": z_str,
    }

    # Chart data: normalized prices
    norm_a = prices[ticker_a] / prices[ticker_a].iloc[0] * 100
    norm_b = prices[ticker_b] / prices[ticker_b].iloc[0] * 100
    normalized_data = json.dumps({
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "a": {"dates": [d.isoformat() for d in norm_a.index], "values": [_safe_float(v) for v in norm_a.values]},
        "b": {"dates": [d.isoformat() for d in norm_b.index], "values": [_safe_float(v) for v in norm_b.values]},
    })

    # Chart data: z-score
    zscore_data = json.dumps({
        "dates": [d.isoformat() for d in spread_data.z_score.index],
        "values": [_safe_float(v) for v in spread_data.z_score.values],
        "entry_threshold": signal_config.entry_threshold,
    })

    # Chart data: spread with signals
    longs = signals_df[signals_df["signal"] == Signal.LONG].index
    shorts = signals_df[signals_df["signal"] == Signal.SHORT].index
    exits = signals_df[signals_df["signal"].isin([Signal.EXIT, Signal.STOP])].index

    def _idx_xy(idx, series):
        matched = series.reindex(idx).dropna()
        return {
            "dates": [d.isoformat() for d in matched.index],
            "values": [_safe_float(v) for v in matched.values],
        }

    spread_signals_data = json.dumps({
        "spread": {"dates": [d.isoformat() for d in spread_data.spread.index], "values": [_safe_float(v) for v in spread_data.spread.values]},
        "mean": {"dates": [d.isoformat() for d in spread_data.spread_mean.index], "values": [_safe_float(v) for v in spread_data.spread_mean.values]},
        "longs": _idx_xy(longs, spread_data.spread),
        "shorts": _idx_xy(shorts, spread_data.spread),
        "exits": _idx_xy(exits, spread_data.spread),
    })

    return render_template(
        "partials/tab_analysis.html",
        metrics=metrics,
        normalized_data=normalized_data,
        zscore_data=zscore_data,
        spread_signals_data=spread_signals_data,
    )


def _render_backtest_tab(a):
    result = a["backtest_result"]

    pf = f"{result.profit_factor:.2f}" if result.profit_factor < 100 else "N/A"
    metrics = {
        "total_return": format_percentage(result.total_return),
        "sharpe_ratio": f"{result.sharpe_ratio:.2f}",
        "max_drawdown": format_percentage(result.max_drawdown),
        "win_rate": format_percentage(result.win_rate),
        "num_trades": str(result.num_trades),
        "ann_return": format_percentage(result.annualized_return),
        "avg_hold": f"{result.avg_bars_held:.0f} days",
        "profit_factor": pf,
    }

    # Equity curve
    equity_data = _series_to_json(result.equity_curve)

    # Returns distribution
    if result.trades:
        returns = [_safe_float(t.return_pct * 100) for t in result.trades]
    else:
        returns = []
    returns_data = json.dumps(returns)

    # Trade table
    trades = []
    for t in result.trades:
        trades.append({
            "entry": t.entry_date.strftime("%Y-%m-%d"),
            "exit": t.exit_date.strftime("%Y-%m-%d"),
            "direction": t.direction,
            "entry_z": f"{t.entry_z:.2f}",
            "exit_z": f"{t.exit_z:.2f}",
            "return_pct": f"{t.return_pct * 100:+.2f}%",
            "days": t.bars_held,
        })

    # Train/test data (optional)
    train_test = None
    split_equity_data = "null"
    tt_result = a.get("train_test_result")
    if tt_result is not None:
        def _format_bt_metrics(bt):
            pf_ = f"{bt.profit_factor:.2f}" if bt.profit_factor < 100 else "N/A"
            return {
                "total_return": format_percentage(bt.total_return),
                "sharpe_ratio": f"{bt.sharpe_ratio:.2f}",
                "max_drawdown": format_percentage(bt.max_drawdown),
                "win_rate": format_percentage(bt.win_rate),
                "num_trades": str(bt.num_trades),
            }

        # Build combined equity curve for split chart
        train_eq = tt_result.train_result.equity_curve
        test_eq = tt_result.test_result.equity_curve
        combined_eq = pd.concat([train_eq, test_eq[~test_eq.index.isin(train_eq.index)]])
        combined_eq = combined_eq.sort_index()
        split_equity_data = _series_to_json(combined_eq)

        train_test = {
            "split_date": tt_result.split_date.strftime("%Y-%m-%d"),
            "overfit_warning": tt_result.overfit_warning,
            "overfit_message": tt_result.overfit_message,
            "train_metrics": _format_bt_metrics(tt_result.train_result),
            "test_metrics": _format_bt_metrics(tt_result.test_result),
        }

    return render_template(
        "partials/tab_backtest.html",
        metrics=metrics,
        equity_data=equity_data,
        returns_data=returns_data,
        trades=trades,
        train_test=train_test,
        split_equity_data=split_equity_data,
    )


def _render_health_tab(a):
    health = a["current_health"]
    rolling = a["rolling_coint"]

    hl = f"{health.half_life:.1f}d" if health.half_life < 1000 else "N/A"
    metrics = {
        "status": "Healthy" if health.is_healthy else "Unhealthy",
        "p_value": f"{health.p_value:.4f}",
        "half_life": hl,
        "hedge_ratio": f"{health.hedge_ratio:.3f}",
    }

    warnings = health.warnings if health.warnings else []
    has_rolling = not rolling.empty

    # Rolling chart data
    if has_rolling:
        p_value_data = json.dumps({
            "dates": [d.isoformat() for d in rolling.index],
            "values": [_safe_float(v) for v in rolling["p_value"].values],
            "max_val": _safe_float(rolling["p_value"].max()),
        })
        hl_capped = rolling["half_life"].clip(upper=60)
        half_life_data = json.dumps({
            "dates": [d.isoformat() for d in rolling.index],
            "values": [_safe_float(v) for v in hl_capped.values],
        })
        hedge_ratio_data = json.dumps({
            "dates": [d.isoformat() for d in rolling.index],
            "values": [_safe_float(v) for v in rolling["hedge_ratio"].values],
        })
    else:
        p_value_data = "null"
        half_life_data = "null"
        hedge_ratio_data = "null"

    return render_template(
        "partials/tab_health.html",
        metrics=metrics,
        warnings=warnings,
        has_rolling=has_rolling,
        p_value_data=p_value_data,
        half_life_data=half_life_data,
        hedge_ratio_data=hedge_ratio_data,
    )


def _render_optimize_tab():
    defaults = {
        "entry_min": 1.0,
        "entry_max": 3.0,
        "entry_step": 0.25,
        "exit_min": -0.5,
        "exit_max": 0.5,
        "exit_step": 0.25,
        "stop_min": 3.0,
        "stop_max": 5.0,
        "stop_step": 0.5,
        "min_trades": 5,
    }

    opt_result = _state.get("optimize")

    return render_template(
        "partials/tab_optimize.html",
        defaults=defaults,
        opt_result=opt_result,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
