"""Features of an uninterrupted OHLCV series, aligned to the event minute."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

Float = NDArray[np.float64]


def ratio(x: Float, scale: Float) -> Float:
    return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)


def rolling(x: Float, size: int) -> Float:
    return sliding_window_view(np.pad(x, (size - 1, 0), constant_values=np.nan), size)


def lag(x: Float, n: int) -> Float:
    return np.pad(x, (n, 0), constant_values=np.nan)[: len(x)]


def features(run: pd.DataFrame, delay: int = 0) -> pd.DataFrame:
    """Training anchors start with the 64th closed bar."""
    result = _computed(run, delay)
    result.iloc[:63] = np.nan
    return result


def inside_window(run: pd.DataFrame, delay: int = 0) -> pd.DataFrame:
    """Four complete 61-bar rows fit inside one 64-minute request at delay zero."""
    if len(run) != 64 or delay not in range(4):
        raise ValueError('A 64-bar request supports delays of 0 to 3 minutes')
    return _computed(run, delay).iloc[60 : 64 - delay].astype('float32')


def _computed(run: pd.DataFrame, delay: int) -> pd.DataFrame:
    """One symbol, closed consecutive bars. Longest lag is 60."""
    if delay not in range(5):
        raise ValueError('Expected a delay from 0 to 4 minutes')
    o, h, low, c, v = run[['open', 'high', 'low', 'close', 'volume']].to_numpy(float).T
    prev = lag(c, 1)
    tr = np.maximum(h, prev) - np.minimum(low, prev)
    scale = rolling(lag(tr, 1), 30).mean(axis=1)
    log_c = np.log(c)
    r = log_c - lag(log_c, 1)
    base = rolling(lag(np.log(np.maximum(h, prev)) - np.log(np.minimum(low, prev)), 1), 30).mean(axis=1)
    f = {
        'atr_pct': scale / c,
        'body': ratio(c - o, scale),
        'range': ratio(h - low, scale),
        'upper': ratio(h - np.maximum(o, c), scale),
        'lower': ratio(np.minimum(o, c) - low, scale),
        'volume_ratio': np.log1p(ratio(v, rolling(v, 30).mean(axis=1))),
        'zero_volume': rolling((v == 0).astype(float), 30).mean(axis=1),
        'flat_returns': rolling((r == 0).astype(float), 30).mean(axis=1),
    }
    for n in (1, 2, 3, 5, 10, 20, 30, 60):
        f[f'mom_{n}'] = ratio(log_c - lag(log_c, n), base)
    for n in (5, 10, 30, 60):
        w = rolling(lag(c, 1), n)
        f[f'from_low_{n}'] = ratio(c - w.min(axis=1), scale)
        f[f'from_high_{n}'] = ratio(c - w.max(axis=1), scale)
        f[f'vol_{n}'] = rolling(r, n).std(axis=1)
        f[f'eff_{n}'] = ratio(log_c - lag(log_c, n), rolling(np.abs(r), n).sum(axis=1))
    for n in (6, 11, 31):
        w = rolling(log_c, n)
        x = np.arange(n) - (n - 1) / 2
        centered = w - w.mean(axis=1, keepdims=True)
        beta = (centered * x).sum(axis=1) / (x @ x)
        f[f'slope_{n}'] = ratio((n - 1) * beta, base)
        f[f'r2_{n}'] = ratio(beta**2 * (x @ x), np.square(centered).sum(axis=1))
    f['ma_gap'] = ratio(rolling(log_c, 3).mean(axis=1) - rolling(log_c, 10).mean(axis=1), base)
    if delay:
        right = sliding_window_view(np.pad(c, (0, delay), constant_values=np.nan), delay + 1)[:, 1:]
        f.update(confirmation(c, scale, right))
    return pd.DataFrame(f, index=run.index)


def confirmation(close: Float, scale: Float, right: Float) -> dict[str, Float]:
    """Only closes through t + delay, scaled using ATR available at t."""
    return {
        'right_low': ratio(right.min(axis=1) - close, scale),
        'right_high': ratio(right.max(axis=1) - close, scale),
        'right_last': ratio(right[:, -1] - close, scale),
    }
