"""Offline v1 labels for closed MarketScreener 1m bars (see label-definition.json)."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
import pandas as pd
from pandas.api.types import is_integer_dtype

FloatArray = NDArray[np.float64]
MINUTE_MS = 60_000
DAY_MS = 86_400_000
HISTORY = 64
RADIUS = 5
ATR_PERIOD = 30
MIN_T_STAT = 2.
MIN_TREND_ATR = 1.
MIN_TURN_ATR = 0.65
NUMERIC_EPS = 1e-14


def _previous_atr(high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
    previous = np.concatenate((close[:1], close[:-1]))
    true_range = np.maximum(high, previous) - np.minimum(low, previous)
    start = HISTORY - 1 - ATR_PERIOD
    windows = sliding_window_view(true_range, ATR_PERIOD)
    return windows[start:len(close) - RADIUS - ATR_PERIOD].mean(axis=1)


def _run_values(prices: FloatArray) -> FloatArray:
    """One finite, uninterrupted run from one instrument."""
    high, low, close = prices.T
    atr = _previous_atr(high, low, close)
    log_high, log_low, log_close = np.log(prices).T
    log_atr = _previous_atr(log_high, log_low, log_close)

    window = 2 * RADIUS + 1
    start = HISTORY - 1 - RADIUS
    closes = sliding_window_view(close, window)[start:]
    log_closes = sliding_window_view(log_close, window)[start:]
    x = np.arange(-RADIUS, RADIUS + 1, dtype='float64')
    sxx = np.dot(x, x)
    centered = log_closes - log_closes.mean(axis=1, keepdims=True)
    slope = (centered * x).sum(axis=1) / sxx
    residual = centered - slope[:, None] * x
    se = np.sqrt(np.square(residual).sum(axis=1) / ((window - 2) * sxx))
    t_stat = np.where(np.abs(slope) > NUMERIC_EPS, np.copysign(np.inf, slope), 0.)
    np.divide(slope, se, out=t_stat, where=se > NUMERIC_EPS)

    amplitude = 2 * RADIUS * np.abs(slope)
    amplitude_atr = np.full(slope.shape, np.nan)
    np.divide(amplitude, log_atr, out=amplitude_atr, where=log_atr > 0)
    directional = (np.abs(t_stat) >= MIN_T_STAT) & (log_atr > 0) & (amplitude >= MIN_TREND_ATR * log_atr)
    direction = np.where(directional, np.sign(slope), 0.)

    left, center, right = closes[:, :RADIUS], closes[:, RADIUS], closes[:, RADIUS + 1:]
    left_low, right_low = left.min(axis=1), right.min(axis=1)
    left_high, right_high = left.max(axis=1), right.max(axis=1)
    min_move = MIN_TURN_ATR * atr
    trough_move = np.minimum(left_high, right_high) - center
    peak_move = center - np.maximum(left_low, right_low)
    trough = (center <= left_low) & (center < right_low) & (trough_move >= min_move)
    peak = (center >= left_high) & (center > right_high) & (peak_move >= min_move)
    # Strict comparison on the right already separates equal-sign events by > RADIUS.
    turn = np.where(atr > 0, trough.astype('int8') - peak.astype('int8'), np.nan)
    turn_strength_atr = np.full(atr.shape, np.nan)
    np.divide(np.where(trough, trough_move, peak_move), atr, out=turn_strength_atr, where=(atr > 0) & (trough | peak))
    return np.column_stack((direction, turn, slope, t_stat, amplitude_atr, turn_strength_atr))


def _symbol_code(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(value)
    raise ValueError('symbol must be a nonempty string or an integer code')


def label_bars(bars: pd.DataFrame, *, cross_midnight: bool = False) -> pd.DataFrame:
    """Return labels and diagnostics aligned to the input's order and index.

    Supply closed 1m bars with a symbol code, UTC epoch-ms integer timestamp and
    positive finite high/low/close. Gaps always split runs. Midnight splits
    runs only for legacy experiments (cross_midnight=False). A row outside the 64-bar history / 5-bar future support stays null.
    """
    required = ['symbol', 'timestamp', 'high', 'low', 'close']
    work = bars.loc[:, required].copy()
    work['symbol'] = work['symbol'].map(_symbol_code)
    if len(work) and (not is_integer_dtype(work['timestamp']) or work['timestamp'].isna().any()):
        raise ValueError('timestamp must contain integer UTC epoch milliseconds')
    if work.duplicated(['symbol', 'timestamp']).any():
        raise ValueError('duplicate (symbol, timestamp)')
    work['_position'] = np.arange(len(work))
    work.sort_values(['symbol', 'timestamp'], inplace=True)
    timestamps = work['timestamp'].to_numpy(dtype='int64')
    if np.any(timestamps % MINUTE_MS != 0):
        raise ValueError('timestamps must be aligned to UTC minutes')
    prices = work[['high', 'low', 'close']].to_numpy(dtype='float64')
    high, low, close = prices.T
    if not np.all(np.isfinite(prices)) or np.any(low <= 0) or np.any((close < low) | (close > high)):
        raise ValueError('expected finite OHLC prices with 0 < low <= close <= high')

    values = np.full((len(work), 6), np.nan)
    available = pd.array([pd.NA] * len(work), dtype='Int64')
    symbols = work['symbol'].to_numpy()
    boundary = (symbols[1:] != symbols[:-1]) | (np.diff(timestamps) != MINUTE_MS)
    if not cross_midnight:
        boundary |= np.diff(timestamps // DAY_MS) != 0
    splits = np.flatnonzero(boundary) + 1
    positions = work['_position'].to_numpy(dtype='int64')
    for start, stop in zip(np.r_[0, splits], np.r_[splits, len(work)], strict=True):
        if stop - start >= HISTORY + RADIUS:
            anchors = positions[start + HISTORY - 1:stop - RADIUS]
            values[anchors] = _run_values(prices[start:stop])
            # The input timestamp is the opening time. Actual delivery is unknown.
            available[anchors] = timestamps[start + HISTORY - 1 + RADIUS:stop] + MINUTE_MS

    return pd.DataFrame(
        {
            'direction': pd.array(values[:, 0], dtype='Int8'),
            'turn': pd.array(values[:, 1], dtype='Int8'),
            'label_available_timestamp': available,
            'slope': values[:, 2],
            't_stat': values[:, 3],
            'amplitude_atr': values[:, 4],
            'turn_strength_atr': values[:, 5],
        },
        index=bars.index,
    )
