# Pairs Trading Research Tool

## Project Overview
Single-user research tool for statistical arbitrage using pairs trading strategies. Flask web UI for running analyses interactively. The goal is to eventually use this for live trading — all design decisions (e.g., walk-forward re-estimation, realistic transaction costs, out-of-sample validation) should reflect that. Avoid shortcuts that wouldn't hold up in production.

## Architecture
- **`pairs_trading/src/`** — Core logic
  - `data.py` — Fetches historical stock prices via yfinance
  - `cointegration.py` — Engle-Granger cointegration tests, hedge ratios, half-life
  - `spread.py` — Price spread construction, z-score calculation
  - `signals.py` — Trading signal generation (LONG/SHORT/EXIT/STOP) based on z-score thresholds
  - `health.py` — Pair relationship health monitoring
  - `backtest.py` — Strategy backtesting with train/test splits
  - `optimize.py` — Signal parameter optimization (entry/exit/stop thresholds)
  - `screening.py` — Sector universe screening for cointegrated pairs
  - `scoring.py` — Composite tradability scoring (0-100) for screened pairs. Hard filters (p-value, half-life, min trades) + weighted backtest metrics (Sharpe 25%, cointegration 20%, half-life 15%, profit factor 15%, max drawdown 15%, num trades 10%). Called from `/run-screen` after `screen_pairs()`.
  - `utils.py` — Formatting helpers
- **`pairs_trading/flask_app.py`** — Flask web app (module-level `_state` dict for single-user state)
- **`pairs_trading/tests/`** — Tests for cointegration, spread, signals
- **`pairs_trading/venv/`** — Python 3.9 virtual environment

## Lessons Learned

### UI/Styling
- **Don't fight Streamlit defaults** — Minimal CSS, use native components where possible, only override what's truly necessary
- **Verify readability** — Light background (#ffffff) + dark text (#1a1a1a), minimum 4.5:1 contrast ratio (WCAG AA)
- **Start simple** — Complex CSS solutions often indicate wrong approach

### Process
- Use plan mode for UI refactors — plan color palette, component styles, typography upfront
- Test in browser immediately — don't stack CSS changes without verifying
- Read requirements carefully — when in doubt, clarify before implementing
