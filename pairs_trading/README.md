# Pairs Trading MVP

A research tool for analyzing and backtesting pairs trading strategies.

## Features

- Cointegration testing (Engle-Granger method)
- Hedge ratio estimation
- Spread construction and z-score monitoring
- Signal generation with configurable thresholds
- Backtesting with realistic transaction costs
- Cointegration health monitoring
- Parameter optimization via grid search
- Interactive web UI

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python flask_app.py
```

Then open http://localhost:5000 in your browser.

## Quick Start

1. Enter two ticker symbols (e.g., PLD and REXR)
2. Select date range (recommend at least 2 years)
3. Click "Load Data"
4. Adjust parameters if desired
5. Click "Run Analysis"
6. Explore the Analysis, Backtest, Health, and Optimize tabs

## How It Works

### Cointegration Testing

Uses the Engle-Granger two-step method:
1. Regress log(A) on log(B) to get hedge ratio
2. Test for cointegration using `statsmodels.coint()` (proper critical values)

### Signal Generation

- **Entry Long:** Z-score < -2.0 (spread is cheap)
- **Entry Short:** Z-score > +2.0 (spread is rich)
- **Exit:** Z-score crosses 0 (mean reversion complete)
- **Stop:** |Z-score| > 4.0 (relationship may be breaking)

### Backtesting

- Walk-forward methodology with monthly re-estimation
- Realistic cost modeling (commissions + slippage)
- Execution assumes next-day fill

### Parameter Optimization

- Grid search over entry/exit/stop z-score thresholds
- Ranks combinations by Sharpe Ratio
- Filters out combos with too few trades
- Enforces logical constraints (entry > exit, stop > entry)

## Project Structure

```
pairs_trading/
├── flask_app.py            # Flask entry point
├── requirements.txt
├── templates/              # Jinja2 HTML templates
├── static/
│   ├── css/                # Stylesheets
│   └── js/                 # Plotly chart functions
├── src/
│   ├── __init__.py
│   ├── data.py             # Data fetching and preprocessing
│   ├── cointegration.py    # Cointegration testing and hedge ratio
│   ├── spread.py           # Spread construction and z-score
│   ├── signals.py          # Signal generation logic
│   ├── health.py           # Cointegration health monitoring
│   ├── backtest.py         # Backtesting engine
│   ├── optimize.py         # Grid search parameter optimization
│   └── utils.py            # Shared utilities
├── tests/
│   ├── test_cointegration.py
│   ├── test_spread.py
│   ├── test_signals.py
│   └── test_backtest.py
└── README.md
```

## Running Tests

```bash
pytest tests/
```

## License

MIT
