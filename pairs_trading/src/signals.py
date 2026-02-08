"""Signal generation logic for pairs trading."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import pandas as pd
import numpy as np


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
    entry_z: Optional[float]        # Z-score at entry, None if flat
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
    # Initialize outputs
    signals = []
    positions = []
    entry_zs = []
    bars_in_trades = []

    # State variables
    current_position = Position.FLAT
    entry_z = None
    bars_in_trade = 0

    for idx, z in z_scores.items():
        # Skip NaN z-scores
        if pd.isna(z):
            signals.append(Signal.HOLD)
            positions.append(current_position)
            entry_zs.append(entry_z)
            bars_in_trades.append(bars_in_trade)
            continue

        signal = Signal.HOLD

        if current_position == Position.FLAT:
            # Check for entry signals
            if z < -config.entry_threshold:
                signal = Signal.LONG
                current_position = Position.LONG
                entry_z = z
                bars_in_trade = 0
            elif z > config.entry_threshold:
                signal = Signal.SHORT
                current_position = Position.SHORT
                entry_z = z
                bars_in_trade = 0

        elif current_position == Position.LONG:
            bars_in_trade += 1
            # Check for stop first (more urgent)
            if z < -config.stop_threshold:
                signal = Signal.STOP
                current_position = Position.FLAT
                entry_z = None
                bars_in_trade = 0
            # Check for exit (mean reversion complete)
            elif z >= -config.exit_threshold:
                signal = Signal.EXIT
                current_position = Position.FLAT
                entry_z = None
                bars_in_trade = 0

        elif current_position == Position.SHORT:
            bars_in_trade += 1
            # Check for stop first
            if z > config.stop_threshold:
                signal = Signal.STOP
                current_position = Position.FLAT
                entry_z = None
                bars_in_trade = 0
            # Check for exit
            elif z <= config.exit_threshold:
                signal = Signal.EXIT
                current_position = Position.FLAT
                entry_z = None
                bars_in_trade = 0

        signals.append(signal)
        positions.append(current_position)
        entry_zs.append(entry_z)
        bars_in_trades.append(bars_in_trade)

    # Create DataFrame
    df = pd.DataFrame({
        'z_score': z_scores.values,
        'signal': signals,
        'position': positions,
        'entry_z': entry_zs,
        'bars_in_trade': bars_in_trades
    }, index=z_scores.index)

    return df


def get_latest_signal(
    z_scores: pd.Series,
    current_position: Position,
    entry_z: Optional[float],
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
    date = z_scores.index[-1]
    z = z_scores.iloc[-1]

    signal = Signal.HOLD
    new_position = current_position
    new_entry_z = entry_z
    new_bars_in_trade = bars_in_trade

    if pd.isna(z):
        return SignalState(
            date=date,
            z_score=float('nan'),
            signal=Signal.HOLD,
            position=current_position,
            entry_z=entry_z,
            bars_in_trade=bars_in_trade
        )

    if current_position == Position.FLAT:
        if z < -config.entry_threshold:
            signal = Signal.LONG
            new_position = Position.LONG
            new_entry_z = z
            new_bars_in_trade = 0
        elif z > config.entry_threshold:
            signal = Signal.SHORT
            new_position = Position.SHORT
            new_entry_z = z
            new_bars_in_trade = 0

    elif current_position == Position.LONG:
        new_bars_in_trade = bars_in_trade + 1
        if z < -config.stop_threshold:
            signal = Signal.STOP
            new_position = Position.FLAT
            new_entry_z = None
            new_bars_in_trade = 0
        elif z >= -config.exit_threshold:
            signal = Signal.EXIT
            new_position = Position.FLAT
            new_entry_z = None
            new_bars_in_trade = 0

    elif current_position == Position.SHORT:
        new_bars_in_trade = bars_in_trade + 1
        if z > config.stop_threshold:
            signal = Signal.STOP
            new_position = Position.FLAT
            new_entry_z = None
            new_bars_in_trade = 0
        elif z <= config.exit_threshold:
            signal = Signal.EXIT
            new_position = Position.FLAT
            new_entry_z = None
            new_bars_in_trade = 0

    return SignalState(
        date=date,
        z_score=z,
        signal=signal,
        position=new_position,
        entry_z=new_entry_z,
        bars_in_trade=new_bars_in_trade
    )
