"""Cointegration health monitoring."""

from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd
import numpy as np

from .cointegration import CointegrationResult


@dataclass
class HealthStatus:
    is_healthy: bool
    p_value: float
    half_life: float
    hedge_ratio: float
    warnings: List[str] = field(default_factory=list)


@dataclass
class HealthConfig:
    p_value_threshold: float = 0.10     # Warn if above this
    half_life_max: float = 30.0         # Warn if above this (days)
    half_life_min: float = 1.0          # Warn if below this (suspicious)
    hedge_ratio_change_threshold: float = 0.3  # Warn if changes more than this


def check_health(
    coint_result: CointegrationResult,
    previous_hedge_ratio: Optional[float] = None,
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
    warnings = []
    is_healthy = True

    # Check p-value
    if coint_result.p_value > config.p_value_threshold:
        warnings.append(
            f"P-value ({coint_result.p_value:.3f}) exceeds threshold "
            f"({config.p_value_threshold}). Cointegration may be breaking down."
        )
        is_healthy = False

    # Check half-life bounds
    if coint_result.half_life > config.half_life_max:
        warnings.append(
            f"Half-life ({coint_result.half_life:.1f} days) exceeds maximum "
            f"({config.half_life_max} days). Mean reversion is too slow."
        )
        is_healthy = False
    elif coint_result.half_life < config.half_life_min:
        warnings.append(
            f"Half-life ({coint_result.half_life:.1f} days) is below minimum "
            f"({config.half_life_min} days). This may indicate data issues."
        )
        is_healthy = False

    # Check hedge ratio stability
    if previous_hedge_ratio is not None:
        hedge_change = abs(coint_result.hedge_ratio - previous_hedge_ratio)
        if hedge_change > config.hedge_ratio_change_threshold:
            warnings.append(
                f"Hedge ratio changed significantly ({hedge_change:.3f}). "
                f"Previous: {previous_hedge_ratio:.3f}, "
                f"Current: {coint_result.hedge_ratio:.3f}"
            )
            is_healthy = False

    return HealthStatus(
        is_healthy=is_healthy,
        p_value=coint_result.p_value,
        half_life=coint_result.half_life,
        hedge_ratio=coint_result.hedge_ratio,
        warnings=warnings
    )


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
    if rolling_coint.empty:
        return pd.DataFrame(columns=[
            'p_value', 'half_life', 'hedge_ratio',
            'p_value_healthy', 'half_life_healthy', 'overall_healthy'
        ])

    df = rolling_coint.copy()

    # Calculate health indicators
    df['p_value_healthy'] = df['p_value'] < config.p_value_threshold

    df['half_life_healthy'] = (
        (df['half_life'] >= config.half_life_min) &
        (df['half_life'] <= config.half_life_max)
    )

    df['overall_healthy'] = df['p_value_healthy'] & df['half_life_healthy']

    return df
