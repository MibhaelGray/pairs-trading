"""Tests for signals module."""

import numpy as np
import pandas as pd
import pytest

from src.signals import (
    Signal, Position, SignalConfig, SignalState,
    generate_signals, get_latest_signal
)


def create_z_score_series(values: list[float]) -> pd.Series:
    """Create z-score series from list of values."""
    dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
    return pd.Series(values, index=dates, name='z_score')


class TestGenerateSignals:
    """Tests for generate_signals function."""

    def test_returns_dataframe(self):
        """Test that function returns a DataFrame."""
        z_scores = create_z_score_series([0, 0.5, -0.5, 0])
        result = generate_signals(z_scores)

        assert isinstance(result, pd.DataFrame)

    def test_dataframe_has_required_columns(self):
        """Test that DataFrame has all required columns."""
        z_scores = create_z_score_series([0, 0.5, -0.5, 0])
        result = generate_signals(z_scores)

        required_columns = ['z_score', 'signal', 'position', 'entry_z', 'bars_in_trade']
        for col in required_columns:
            assert col in result.columns

    def test_long_entry_signal(self):
        """Test that LONG signal is generated when z-score < -entry_threshold."""
        # z-score drops below -2.0
        z_scores = create_z_score_series([0, -1, -2.5, -2])
        config = SignalConfig(entry_threshold=2.0)
        result = generate_signals(z_scores, config)

        # Should have LONG signal at index 2 (z=-2.5)
        assert result['signal'].iloc[2] == Signal.LONG
        assert result['position'].iloc[2] == Position.LONG

    def test_short_entry_signal(self):
        """Test that SHORT signal is generated when z-score > +entry_threshold."""
        z_scores = create_z_score_series([0, 1, 2.5, 2])
        config = SignalConfig(entry_threshold=2.0)
        result = generate_signals(z_scores, config)

        # Should have SHORT signal at index 2 (z=2.5)
        assert result['signal'].iloc[2] == Signal.SHORT
        assert result['position'].iloc[2] == Position.SHORT

    def test_exit_from_long(self):
        """Test EXIT signal when long position and z-score crosses zero."""
        # Enter long at -2.5, exit when crossing 0
        z_scores = create_z_score_series([-2.5, -1.5, -0.5, 0.5])
        config = SignalConfig(entry_threshold=2.0, exit_threshold=0.0)
        result = generate_signals(z_scores, config)

        # Enter long at index 0
        assert result['signal'].iloc[0] == Signal.LONG

        # Exit at index 3 when z crosses above -exit_threshold (0)
        assert result['signal'].iloc[3] == Signal.EXIT
        assert result['position'].iloc[3] == Position.FLAT

    def test_exit_from_short(self):
        """Test EXIT signal when short position and z-score crosses zero."""
        z_scores = create_z_score_series([2.5, 1.5, 0.5, -0.5])
        config = SignalConfig(entry_threshold=2.0, exit_threshold=0.0)
        result = generate_signals(z_scores, config)

        # Enter short at index 0
        assert result['signal'].iloc[0] == Signal.SHORT

        # Exit at index 3 when z crosses below exit_threshold (0)
        assert result['signal'].iloc[3] == Signal.EXIT

    def test_stop_from_long(self):
        """Test STOP signal when long position and z-score exceeds stop threshold."""
        z_scores = create_z_score_series([-2.5, -3, -4.5])
        config = SignalConfig(entry_threshold=2.0, stop_threshold=4.0)
        result = generate_signals(z_scores, config)

        # Enter long at index 0
        assert result['signal'].iloc[0] == Signal.LONG

        # Stop at index 2 when z < -4.0
        assert result['signal'].iloc[2] == Signal.STOP
        assert result['position'].iloc[2] == Position.FLAT

    def test_stop_from_short(self):
        """Test STOP signal when short position and z-score exceeds stop threshold."""
        z_scores = create_z_score_series([2.5, 3, 4.5])
        config = SignalConfig(entry_threshold=2.0, stop_threshold=4.0)
        result = generate_signals(z_scores, config)

        # Enter short at index 0
        assert result['signal'].iloc[0] == Signal.SHORT

        # Stop at index 2 when z > 4.0
        assert result['signal'].iloc[2] == Signal.STOP

    def test_no_position_flip_without_exit(self):
        """Test that position doesn't flip directly from LONG to SHORT."""
        # Try to go from long to short without exiting
        z_scores = create_z_score_series([-2.5, -1, 0, 1, 2.5])
        config = SignalConfig(entry_threshold=2.0, exit_threshold=0.0)
        result = generate_signals(z_scores, config)

        # Enter long at 0, should exit at index 2 or 3
        # Then could enter short at index 4
        positions = result['position'].tolist()

        # Check no direct LONG->SHORT transition
        for i in range(1, len(positions)):
            if positions[i-1] == Position.LONG:
                assert positions[i] in [Position.LONG, Position.FLAT]

    def test_hold_signal_when_no_action(self):
        """Test that HOLD signal is generated when no action needed."""
        z_scores = create_z_score_series([0, 0.5, -0.5, 0])
        config = SignalConfig(entry_threshold=2.0)
        result = generate_signals(z_scores, config)

        # All should be HOLD since never reach entry threshold
        assert all(s == Signal.HOLD for s in result['signal'])

    def test_bars_in_trade_tracking(self):
        """Test that bars_in_trade is correctly tracked."""
        z_scores = create_z_score_series([-2.5, -2.0, -1.5, -1.0, -0.5])
        config = SignalConfig(entry_threshold=2.0, exit_threshold=0.5)
        result = generate_signals(z_scores, config)

        # Enter at 0, should count up
        assert result['bars_in_trade'].iloc[0] == 0  # Entry bar
        assert result['bars_in_trade'].iloc[1] == 1
        assert result['bars_in_trade'].iloc[2] == 2

    def test_entry_z_tracking(self):
        """Test that entry_z is correctly tracked."""
        z_scores = create_z_score_series([-2.5, -2.0, -1.5])
        config = SignalConfig(entry_threshold=2.0)
        result = generate_signals(z_scores, config)

        # Entry z should be the z-score at entry
        assert result['entry_z'].iloc[0] == -2.5
        assert result['entry_z'].iloc[1] == -2.5
        assert result['entry_z'].iloc[2] == -2.5

    def test_handles_nan_values(self):
        """Test that NaN z-scores are handled gracefully."""
        z_scores = create_z_score_series([np.nan, np.nan, -2.5, -2.0])
        result = generate_signals(z_scores)

        # Should have HOLD for NaN values
        assert result['signal'].iloc[0] == Signal.HOLD
        assert result['signal'].iloc[1] == Signal.HOLD


class TestGetLatestSignal:
    """Tests for get_latest_signal function."""

    def test_returns_signal_state(self):
        """Test that function returns SignalState."""
        z_scores = create_z_score_series([0, 0.5])
        result = get_latest_signal(z_scores, Position.FLAT, None, 0)

        assert isinstance(result, SignalState)

    def test_flat_to_long(self):
        """Test signal from FLAT when z-score triggers LONG."""
        z_scores = create_z_score_series([0, -2.5])
        config = SignalConfig(entry_threshold=2.0)
        result = get_latest_signal(z_scores, Position.FLAT, None, 0, config)

        assert result.signal == Signal.LONG
        assert result.position == Position.LONG

    def test_flat_to_short(self):
        """Test signal from FLAT when z-score triggers SHORT."""
        z_scores = create_z_score_series([0, 2.5])
        config = SignalConfig(entry_threshold=2.0)
        result = get_latest_signal(z_scores, Position.FLAT, None, 0, config)

        assert result.signal == Signal.SHORT
        assert result.position == Position.SHORT

    def test_long_to_exit(self):
        """Test EXIT signal when in LONG position."""
        z_scores = create_z_score_series([-2.5, 0.5])
        config = SignalConfig(entry_threshold=2.0, exit_threshold=0.0)
        result = get_latest_signal(z_scores, Position.LONG, -2.5, 5, config)

        assert result.signal == Signal.EXIT
        assert result.position == Position.FLAT

    def test_hold_when_no_action(self):
        """Test HOLD signal when no action needed."""
        z_scores = create_z_score_series([0, 0.5])
        result = get_latest_signal(z_scores, Position.FLAT, None, 0)

        assert result.signal == Signal.HOLD
        assert result.position == Position.FLAT

    def test_date_is_latest(self):
        """Test that date is the most recent date."""
        z_scores = create_z_score_series([0, 0.5, 1.0])
        result = get_latest_signal(z_scores, Position.FLAT, None, 0)

        assert result.date == z_scores.index[-1]

    def test_z_score_is_latest(self):
        """Test that z_score is the most recent value."""
        z_scores = create_z_score_series([0, 0.5, 1.0])
        result = get_latest_signal(z_scores, Position.FLAT, None, 0)

        assert result.z_score == 1.0
