# Pairs Trading MVP - Implementation Specification

## Overview

Build a pairs trading research tool that allows users to:
1. Test cointegration between two equities
2. Estimate the optimal hedge ratio
3. Construct and monitor the spread
4. Generate entry/exit signals based on z-score thresholds
5. Track cointegration health over time
6. Backtest the strategy with realistic costs
7. Visualize everything through a clean web UI

This is a single-pair research tool operating on daily bars. No pair discovery, no portfolio management, no automation. Keep it simple.

---

## Tech Stack

- **Backend:** Python 3.11+
- **Data:** yfinance for price data
- **Statistics:** statsmodels, numpy, pandas
- **Backtesting:** custom implementation (no framework)
- **Frontend:** Streamlit
- **Charts:** Plotly

---

## Directory Structure

```
pairs_trading/
├── app.py                  # Streamlit entry point
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py             # Data fetching and preprocessing
│   ├── cointegration.py    # Cointegration testing and hedge ratio
│   ├── spread.py           # Spread construction and z-score
│   ├── signals.py          # Signal generation logic
│   ├── health.py           # Cointegration health monitoring
│   ├── backtest.py         # Backtesting engine
│   └── utils.py            # Shared utilities
├── tests/
│   ├── __init__.py
│   ├── test_cointegration.py
│   ├── test_spread.py
│   ├── test_signals.py
│   └── test_backtest.py
└── README.md
```

---

## Module Specifications

### 1. data.py

**Purpose:** Fetch and preprocess price data.

**Functions:**

```python
def fetch_prices(ticker: str, start_date: str, end_date: str) -> pd.Series:
    """
    Fetch adjusted close prices for a single ticker.
    
    Args:
        ticker: Stock symbol (e.g., "PLD")
        start_date: ISO format date string "YYYY-MM-DD"
        end_date: ISO format date string "YYYY-MM-DD"
    
    Returns:
        pd.Series with DatetimeIndex and adjusted close prices.
        Series name should be the ticker.
    
    Raises:
        ValueError: If ticker not found or insufficient data.
    """


def fetch_pair_prices(
    ticker_a: str, 
    ticker_b: str, 
    start_date: str, 
    end_date: str
) -> pd.DataFrame:
    """
    Fetch adjusted close prices for a pair of tickers.
    
    Args:
        ticker_a: First stock symbol
        ticker_b: Second stock symbol
        start_date: ISO format date string
        end_date: ISO format date string
    
    Returns:
        pd.DataFrame with DatetimeIndex and columns [ticker_a, ticker_b].
        Rows with any NaN values should be dropped.
    
    Raises:
        ValueError: If either ticker not found or insufficient overlapping data.
    """


def validate_data(prices: pd.DataFrame, min_observations: int = 252) -> bool:
    """
    Validate that price data meets minimum requirements.
    
    Args:
        prices: DataFrame from fetch_pair_prices
        min_observations: Minimum number of rows required
    
    Returns:
        True if valid, raises ValueError otherwise.
    """
```

**Implementation Notes:**
- Use yfinance for data fetching
- Always use adjusted close prices (accounts for splits and dividends)
- Handle weekends/holidays gracefully (yfinance handles this)
- Log any data gaps > 5 consecutive trading days as warnings

---

### 2. cointegration.py

**Purpose:** Test for cointegration and estimate hedge ratio.

**Functions:**

```python
from dataclasses import dataclass

@dataclass
class CointegrationResult:
    is_cointegrated: bool      # True if p_value < threshold
    p_value: float             # ADF test p-value
    test_statistic: float      # ADF test statistic
    critical_values: dict      # {"1%": x, "5%": y, "10%": z}
    hedge_ratio: float         # β from regression
    intercept: float           # α from regression
    half_life: float           # Mean reversion half-life in days
    residuals: pd.Series       # Regression residuals (the spread)


def test_cointegration(
    prices_a: pd.Series,
    prices_b: pd.Series,
    significance_level: float = 0.05
) -> CointegrationResult:
    """
    Run Engle-Granger cointegration test.
    
    Method:
        1. Take log of both price series
        2. Regress log(A) = α + β*log(B) + ε using OLS
        3. Run ADF test on residuals ε
        4. Calculate half-life from AR(1) fit on residuals
    
    Args:
        prices_a: Price series for asset A (dependent variable)
        prices_b: Price series for asset B (independent variable)
        significance_level: p-value threshold for cointegration (default 0.05)
    
    Returns:
        CointegrationResult dataclass with all test outputs.
    
    Notes:
        - Use statsmodels OLS for regression
        - Use statsmodels adfuller for ADF test
        - Half-life = -log(2) / log(φ) where φ is AR(1) coefficient
        - If φ >= 1, set half_life to infinity (np.inf)
    """


def estimate_hedge_ratio(
    prices_a: pd.Series,
    prices_b: pd.Series
) -> tuple[float, float]:
    """
    Estimate hedge ratio using OLS on log prices.
    
    This is a convenience function that extracts just the hedge ratio
    without running the full ADF test.
    
    Args:
        prices_a: Price series for asset A
        prices_b: Price series for asset B
    
    Returns:
        Tuple of (hedge_ratio, intercept)
    """


def rolling_cointegration(
    prices_a: pd.Series,
    prices_b: pd.Series,
    window: int = 252,
    step: int = 21
) -> pd.DataFrame:
    """
    Calculate rolling cointegration statistics.
    
    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        window: Lookback window in days (default 252 = 1 year)
        step: Days between calculations (default 21 = ~1 month)
    
    Returns:
        pd.DataFrame with columns:
            - date: End date of each window
            - p_value: ADF p-value
            - hedge_ratio: Estimated β
            - half_life: Mean reversion half-life
        
        Index should be the date column.
    """
```

**Implementation Notes:**
- Use statsmodels.api.OLS for regression
- Use statsmodels.tsa.stattools.adfuller for ADF test with maxlag="AIC"
- For AR(1) half-life, regress spread(t) on spread(t-1), extract coefficient
- Handle edge cases: if φ <= 0, half_life should be 0 (instant reversion, suspicious)

---

### 3. spread.py

**Purpose:** Construct spreads and calculate z-scores.

**Functions:**

```python
@dataclass
class SpreadData:
    spread: pd.Series          # The spread series
    z_score: pd.Series         # Standardized z-scores
    spread_mean: pd.Series     # Rolling mean
    spread_std: pd.Series      # Rolling std
    upper_band: pd.Series      # Mean + 2*std
    lower_band: pd.Series      # Mean - 2*std


def construct_spread(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    intercept: float = 0.0
) -> pd.Series:
    """
    Construct the spread from log prices.
    
    Formula:
        spread = log(A) - hedge_ratio * log(B) - intercept
    
    Args:
        prices_a: Price series for asset A
        prices_b: Price series for asset B
        hedge_ratio: β from cointegration regression
        intercept: α from cointegration regression (optional, can be 0)
    
    Returns:
        pd.Series of spread values with same index as inputs.
    """


def calculate_zscore(
    spread: pd.Series,
    lookback: int = 20
) -> SpreadData:
    """
    Calculate z-score and Bollinger bands for the spread.
    
    Args:
        spread: Spread series from construct_spread
        lookback: Rolling window for mean/std calculation (default 20 days)
    
    Returns:
        SpreadData with all computed series.
    
    Notes:
        - z_score = (spread - rolling_mean) / rolling_std
        - First `lookback - 1` values will be NaN
        - upper_band = spread_mean + 2 * spread_std
        - lower_band = spread_mean - 2 * spread_std
    """


def get_current_state(spread_data: SpreadData) -> dict:
    """
    Get the current (most recent) state of the spread.
    
    Args:
        spread_data: SpreadData from calculate_zscore
    
    Returns:
        dict with keys:
            - date: Most recent date
            - spread: Current spread value
            - z_score: Current z-score
            - spread_mean: Current rolling mean
            - spread_std: Current rolling std
    """
```

---

### 4. signals.py

**Purpose:** Generate trading signals from z-scores.

**Functions:**

```python
from enum import Enum

class Signal(Enum):
    LONG = "LONG"           # Long spread: long A, short B
    SHORT = "SHORT"         # Short spread: short A, long B
    EXIT = "EXIT"           # Close position
    STOP = "STOP"           # Stop loss triggered
    HOLD = "HOLD"           # No action


class Position(Enum):
    FLAT = "FLAT"
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class SignalConfig:
    entry_threshold: float = 2.0    # Z-score to enter
    exit_threshold: float = 0.0     # Z-score to exit (at mean)
    stop_threshold: float = 4.0     # Z-score to stop out


@dataclass 
class SignalState:
    date: pd.Timestamp
    z_score: float
    signal: Signal
    position: Position
    entry_z: float | None           # Z-score at entry, None if flat
    bars_in_trade: int              # Days in current position


def generate_signals(
    z_scores: pd.Series,
    config: SignalConfig = SignalConfig()
) -> pd.DataFrame:
    """
    Generate trading signals from z-score series.
    
    Signal Logic:
        Entry:
            - If flat and z_score < -entry_threshold: LONG signal
            - If flat and z_score > +entry_threshold: SHORT signal
        
        Exit:
            - If long and z_score >= -exit_threshold: EXIT signal
            - If short and z_score <= +exit_threshold: EXIT signal
        
        Stop:
            - If long and z_score < -stop_threshold: STOP signal
            - If short and z_score > +stop_threshold: STOP signal
        
        Otherwise: HOLD signal
    
    Args:
        z_scores: Series of z-scores with DatetimeIndex
        config: SignalConfig with thresholds
    
    Returns:
        pd.DataFrame with columns:
            - z_score: The input z-score
            - signal: Signal enum value
            - position: Position enum value (state after signal)
            - entry_z: Z-score at entry (NaN if flat)
            - bars_in_trade: Days in current position
    
    Notes:
        - Signals are generated assuming execution at NEXT bar's open
        - This means the signal on date T triggers a trade on date T+1
        - Track position state through the series
    """


def get_latest_signal(
    z_scores: pd.Series,
    current_position: Position,
    entry_z: float | None,
    bars_in_trade: int,
    config: SignalConfig = SignalConfig()
) -> SignalState:
    """
    Get signal for the most recent z-score given current position.
    
    This is for live/forward use, not backtesting.
    
    Args:
        z_scores: Series with at least one value
        current_position: Current position state
        entry_z: Z-score at entry if in position
        bars_in_trade: Days in current position
        config: Signal thresholds
    
    Returns:
        SignalState for the most recent date.
    """
```

**Implementation Notes:**
- Be careful with the state machine logic
- Position transitions: FLAT -> LONG or SHORT -> FLAT
- No position flipping (LONG -> SHORT) without going through FLAT
- STOP signal also moves to FLAT

---

### 5. health.py

**Purpose:** Monitor cointegration health over time.

**Functions:**

```python
@dataclass
class HealthStatus:
    is_healthy: bool
    p_value: float
    half_life: float
    hedge_ratio: float
    warnings: list[str]


@dataclass
class HealthConfig:
    p_value_threshold: float = 0.10     # Warn if above this
    half_life_max: float = 30.0         # Warn if above this (days)
    half_life_min: float = 1.0          # Warn if below this (suspicious)
    hedge_ratio_change_threshold: float = 0.3  # Warn if changes more than this


def check_health(
    coint_result: CointegrationResult,
    previous_hedge_ratio: float | None = None,
    config: HealthConfig = HealthConfig()
) -> HealthStatus:
    """
    Check cointegration health and return status with warnings.
    
    Checks:
        1. p_value < p_value_threshold (cointegration still holds)
        2. half_life_min < half_life < half_life_max (reasonable reversion speed)
        3. If previous_hedge_ratio provided, check it hasn't changed too much
    
    Args:
        coint_result: Result from test_cointegration
        previous_hedge_ratio: Hedge ratio from previous period (optional)
        config: Health thresholds
    
    Returns:
        HealthStatus with is_healthy=True only if all checks pass.
        warnings list contains human-readable warning messages.
    """


def create_health_dashboard_data(
    rolling_coint: pd.DataFrame,
    config: HealthConfig = HealthConfig()
) -> pd.DataFrame:
    """
    Prepare data for health dashboard visualization.
    
    Args:
        rolling_coint: Output from rolling_cointegration
        config: Health thresholds for warning zones
    
    Returns:
        pd.DataFrame with columns:
            - date
            - p_value
            - half_life  
            - hedge_ratio
            - p_value_healthy: bool
            - half_life_healthy: bool
            - overall_healthy: bool
    """
```

---

### 6. backtest.py

**Purpose:** Run backtests with realistic assumptions.

**Functions:**

```python
@dataclass
class BacktestConfig:
    initial_capital: float = 100000.0
    cost_per_trade_bps: float = 10.0    # 10 bps per leg = 20 bps round trip
    slippage_bps: float = 5.0           # 5 bps slippage per leg
    signal_config: SignalConfig = SignalConfig()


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
    
    Methodology:
        1. Construct spread using provided hedge ratio
        2. Calculate rolling z-scores
        3. Generate signals using signal config
        4. Simulate trades:
            - Signal on day T executes at day T+1 open (use T+1 close as proxy)
            - Position size: equal dollar amounts adjusted by hedge ratio
            - Apply costs and slippage on entry and exit
        5. Calculate equity curve and statistics
    
    Position Sizing:
        For $C capital and hedge_ratio β:
            - Long spread: long $C/(1+β) of A, short $C*β/(1+β) of B
            - Short spread: short $C/(1+β) of A, long $C*β/(1+β) of B
    
    P&L Calculation:
        For a long spread position:
            pnl = position_A * (price_A_exit - price_A_entry) 
                - position_B * (price_B_exit - price_B_entry)
                - costs
    
    Args:
        prices_a: Full price series for asset A
        prices_b: Full price series for asset B
        hedge_ratio: β from cointegration
        intercept: α from cointegration
        z_score_lookback: Rolling window for z-score
        config: Backtest configuration
    
    Returns:
        BacktestResult with all statistics and trade list.
    
    Notes:
        - Skip first `z_score_lookback` days (no signal possible)
        - Use log returns for spread but actual prices for P&L
        - Costs = 2 * (cost_per_trade_bps + slippage_bps) / 10000 * capital
          (factor of 2 because two legs)
    """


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
    
    Notes:
        - First trade can only happen after estimation_window + z_score_lookback days
        - If cointegration breaks during trading window, continue trading
          (the health check is for monitoring, not automatic exit)
        - Track which periods were skipped due to no cointegration
    """
```

**Implementation Notes:**
- Be very careful with indexing and look-ahead bias
- Signal on day T means you see T's close, decide to trade, execute at T+1
- For simplicity, use T+1 close as execution price (realistic enough for daily)
- Sharpe ratio = mean(daily_returns) / std(daily_returns) * sqrt(252)
- Max drawdown = max peak-to-trough decline in equity curve

---

### 7. utils.py

**Purpose:** Shared utility functions.

```python
def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a decimal as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_currency(value: float) -> str:
    """Format a number as currency."""
    return f"${value:,.2f}"


def annualize_return(total_return: float, days: int) -> float:
    """Annualize a total return given number of trading days."""
    if days <= 0:
        return 0.0
    return (1 + total_return) ** (252 / days) - 1


def calculate_sharpe(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate annualized Sharpe ratio."""
    excess_returns = returns - risk_free_rate / 252
    if excess_returns.std() == 0:
        return 0.0
    return excess_returns.mean() / excess_returns.std() * np.sqrt(252)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown as a positive percentage."""
    rolling_max = equity_curve.expanding().max()
    drawdown = (equity_curve - rolling_max) / rolling_max
    return abs(drawdown.min())
```

---

## Streamlit App Specification (app.py)

### Layout

The app should have a clean, professional layout with the following structure:

```
┌─────────────────────────────────────────────────────────────┐
│  Pairs Trading Research Tool                                │
├─────────────────────────────────────────────────────────────┤
│  SIDEBAR                          │  MAIN CONTENT           │
│  ─────────                        │                         │
│  Ticker A: [____]                 │  Tab: Analysis          │
│  Ticker B: [____]                 │  Tab: Backtest          │
│  Start Date: [____]               │  Tab: Health            │
│  End Date: [____]                 │                         │
│  [Load Data]                      │                         │
│                                   │                         │
│  ── Parameters ──                 │                         │
│  Z-Score Lookback: [20]           │                         │
│  Entry Threshold: [2.0]           │                         │
│  Exit Threshold: [0.0]            │                         │
│  Stop Threshold: [4.0]            │                         │
│                                   │                         │
│  ── Costs ──                      │                         │
│  Cost (bps): [10]                 │                         │
│  Slippage (bps): [5]              │                         │
│                                   │                         │
│  [Run Analysis]                   │                         │
└─────────────────────────────────────────────────────────────┘
```

### Tab 1: Analysis

Display after clicking "Run Analysis":

**Section 1: Cointegration Results**
- Card/box showing:
  - Cointegration status (✓ Cointegrated / ✗ Not Cointegrated)
  - p-value
  - Test statistic
  - Critical values (1%, 5%, 10%)
  - Hedge ratio (β)
  - Half-life (days)

**Section 2: Price Chart**
- Plotly chart with:
  - Normalized prices of both assets (start at 100)
  - Two y-axes not needed if normalized
  - Title: "{Ticker A} vs {Ticker B} - Normalized Prices"

**Section 3: Spread Chart**
- Plotly chart with:
  - Spread line
  - Rolling mean line
  - Upper band (+2σ) as dashed line
  - Lower band (-2σ) as dashed line
  - Entry signals marked (green triangles for long, red triangles for short)
  - Exit signals marked (gray circles)
  - Title: "Spread with Bollinger Bands"

**Section 4: Z-Score Chart**
- Plotly chart with:
  - Z-score line
  - Horizontal lines at entry_threshold, -entry_threshold, 0
  - Shaded regions beyond stop_threshold
  - Title: "Z-Score"

**Section 5: Current State**
- Card showing:
  - Current z-score
  - Current signal
  - Current position recommendation
  - Days since last signal

### Tab 2: Backtest

**Section 1: Summary Statistics**
- Grid of metric cards:
  - Total Return
  - Annualized Return
  - Sharpe Ratio
  - Max Drawdown
  - Win Rate
  - Number of Trades
  - Avg Holding Period
  - Profit Factor

**Section 2: Equity Curve**
- Plotly chart with:
  - Equity curve line
  - Drawdown periods shaded in red
  - Title: "Equity Curve"

**Section 3: Trade Table**
- Dataframe/table with all trades:
  - Entry Date
  - Exit Date
  - Direction
  - Entry Z
  - Exit Z
  - Return %
  - Days Held
- Sortable columns
- Color code: green for positive returns, red for negative

**Section 4: Return Distribution**
- Histogram of trade returns
- Title: "Trade Return Distribution"

### Tab 3: Health

**Section 1: Current Health Status**
- Large status indicator (green/yellow/red)
- List of any warnings

**Section 2: Rolling P-Value Chart**
- Plotly chart with:
  - Rolling p-value over time
  - Horizontal line at 0.05 (threshold)
  - Horizontal line at 0.10 (warning)
  - Shaded region above 0.10 in red
  - Title: "Rolling Cointegration P-Value"

**Section 3: Rolling Half-Life Chart**
- Plotly chart with:
  - Rolling half-life over time
  - Horizontal lines at min (1) and max (30) thresholds
  - Title: "Rolling Half-Life (Days)"

**Section 4: Rolling Hedge Ratio Chart**
- Plotly chart with:
  - Rolling hedge ratio over time
  - Title: "Rolling Hedge Ratio"

---

## UI Styling Guidelines

1. **Color Scheme:**
   - Background: white or very light gray
   - Primary: dark blue (#1f77b4)
   - Success: green (#2ca02c)
   - Warning: orange (#ff7f0e)
   - Danger: red (#d62728)
   - Neutral: gray (#7f7f7f)

2. **Charts:**
   - Use Plotly with clean, minimal styling
   - Remove unnecessary gridlines
   - Clear axis labels
   - Legends only when needed
   - Consistent color usage across charts

3. **Metrics:**
   - Display in card-like containers
   - Large numbers, smaller labels
   - Use appropriate formatting (%, $, decimals)

4. **General:**
   - No clutter
   - Adequate whitespace
   - Clear section headers
   - Responsive layout (use st.columns appropriately)

---

## Testing Requirements

Write unit tests for core functionality:

### test_cointegration.py
- Test with known cointegrated series (create synthetic)
- Test with known non-cointegrated series (two random walks)
- Test hedge ratio estimation accuracy
- Test half-life calculation

### test_spread.py
- Test spread construction with known values
- Test z-score calculation
- Test that bands are correctly positioned

### test_signals.py
- Test signal generation state machine
- Test entry signals fire at correct thresholds
- Test exit signals fire at correct thresholds
- Test stop signals fire at correct thresholds
- Test no position flipping without exit

### test_backtest.py
- Test P&L calculation with known trade
- Test cost calculation
- Test equity curve construction
- Test statistics calculations (Sharpe, drawdown, etc.)

Use pytest. Each test file should be runnable independently.

---

## requirements.txt

```
yfinance>=0.2.36
pandas>=2.0.0
numpy>=1.24.0
statsmodels>=0.14.0
plotly>=5.18.0
streamlit>=1.31.0
pytest>=8.0.0
```

---

## README.md Content

```markdown
# Pairs Trading MVP

A research tool for analyzing and backtesting pairs trading strategies.

## Features

- Cointegration testing (Engle-Granger method)
- Hedge ratio estimation
- Spread construction and z-score monitoring
- Signal generation with configurable thresholds
- Backtesting with realistic transaction costs
- Cointegration health monitoring
- Interactive web UI

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Quick Start

1. Enter two ticker symbols (e.g., PLD and REXR)
2. Select date range (recommend at least 2 years)
3. Click "Load Data"
4. Adjust parameters if desired
5. Click "Run Analysis"
6. Explore the Analysis, Backtest, and Health tabs

## How It Works

### Cointegration Testing

Uses the Engle-Granger two-step method:
1. Regress log(A) on log(B) to get hedge ratio
2. Test residuals for stationarity using ADF test

### Signal Generation

- **Entry Long:** Z-score < -2.0 (spread is cheap)
- **Entry Short:** Z-score > +2.0 (spread is rich)
- **Exit:** Z-score crosses 0 (mean reversion complete)
- **Stop:** |Z-score| > 4.0 (relationship may be breaking)

### Backtesting

- Walk-forward methodology with monthly re-estimation
- Realistic cost modeling (commissions + slippage)
- Execution assumes next-day fill

## License

MIT
```

---

## Implementation Order

Build in this order to enable incremental testing:

1. `utils.py` - No dependencies
2. `data.py` - Test with real tickers
3. `cointegration.py` - Test with fetched data
4. `spread.py` - Depends on cointegration output
5. `signals.py` - Depends on spread output
6. `health.py` - Depends on cointegration output
7. `backtest.py` - Depends on all above
8. `app.py` - Integrates everything
9. Tests - Write after each module

---

## Key Implementation Warnings

1. **Look-ahead bias:** Never use future data. Signals on day T can only use data up to day T's close.

2. **Index alignment:** When combining series, always align on index. Use pandas operations that handle this automatically.

3. **NaN handling:** Rolling calculations produce NaNs at the start. Handle gracefully, don't let them propagate into signals.

4. **Log prices:** Use log prices for spread construction but actual prices for P&L calculation.

5. **Hedge ratio sign:** The hedge ratio should typically be positive for similar assets. If negative, something is wrong.

6. **State management:** Signal generation is stateful (depends on current position). Track state carefully through the backtest.

7. **Cost calculation:** Costs apply to both legs, on entry and exit. That's 4 cost events per round trip.

8. **Division by zero:** Check for zero standard deviation in z-score calculation.

---

## Final Checklist

Before considering the MVP complete:

- [ ] All modules implemented per specification
- [ ] All unit tests passing
- [ ] App runs without errors
- [ ] Can successfully analyze PLD/REXR pair as sanity check
- [ ] Backtest produces reasonable results (not obviously broken)
- [ ] Health tab shows rolling statistics
- [ ] UI is clean and responsive
- [ ] README is accurate
- [ ] No hardcoded values (all configurable via UI or config classes)
