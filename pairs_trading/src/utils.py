"""Shared utility functions for pairs trading."""

import numpy as np
import pandas as pd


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
    if len(returns) == 0:
        return 0.0
    excess_returns = returns - risk_free_rate / 252
    if excess_returns.std() == 0:
        return 0.0
    return excess_returns.mean() / excess_returns.std() * np.sqrt(252)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown as a positive percentage."""
    if len(equity_curve) == 0:
        return 0.0
    rolling_max = equity_curve.expanding().max()
    drawdown = (equity_curve - rolling_max) / rolling_max
    return abs(drawdown.min())
