"""Past-only price path statistics for Turn. Commands are run from the project root."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from audit_rd import DAYS
from continuous_data import RAW, WORK, day_frame, midnight
from features import Float, lag, ratio, rolling
from labels_v1 import DAY_MS, HISTORY, MIN_TURN_ATR, MINUTE_MS, RADIUS
from market_study import FOLDS
from prepare import CACHE, OUT

RESULT = OUT / 'lab21'
LOCAL = CACHE / 'lab21'


def path_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Use only the last 64 consecutive rows per anchor. Ignore incomplete leading rows."""
    o, h, low, c, v = bars[['open', 'high', 'low', 'close', 'volume']].to_numpy(float).T
    prev = lag(c, 1)
    tr = np.maximum(h, prev) - np.minimum(low, prev)
    atr = rolling(lag(tr, 1), 30).mean(axis=1)
    left = rolling(prev, RADIUS)
    minimum, maximum = left.min(axis=1), left.max(axis=1)
    up = (c <= minimum) & (maximum - c >= MIN_TURN_ATR * atr)
    down = (c >= maximum) & (c - minimum >= MIN_TURN_ATR * atr)
    side = np.where(atr > 0, up.astype(float) - down, 0)
    # A prior candidate at u is fully observable at u+5. At t the oldest
    # such candidate is t-32, using TR at t-62 with previous close t-63.
    end = rolling(c, RADIUS)
    base, sign = lag(c, RADIUS), lag(side, RADIUS)
    right_max, right_min = end.max(axis=1), end.min(axis=1)
    bounce = np.where(sign > 0, right_max - base, base - right_min)
    survived = np.where(sign > 0, right_min > base, right_max < base)
    hit = (sign != 0) & survived & (bounce >= MIN_TURN_ATR * lag(atr, RADIUS))

    def count(x: NDArray[np.bool_], n: int = 28) -> Float:
        return rolling(x.astype(float), n).sum(axis=1)

    n = count(sign != 0)
    n_up = count(sign > 0)
    n_side = np.where(side > 0, n_up, n - n_up)
    n_right = count(hit)
    n_pos = count(hit & (sign > 0))
    n_success = np.where(side > 0, n_pos, n_right - n_pos)
    prior = rolling(lag(side, 1), 5)
    same = prior == side[:, None]
    d = c - prev
    step = rolling(np.where(d != 0, abs(d), np.inf), 63).min(axis=1)
    tick = np.where(np.isfinite(step), step, 0)
    matches = np.isclose(rolling(abs(d), 63), tick[:, None], rtol=1e-6, atol=0)
    rng = h - low
    body = c - o
    q = np.where(side > 0, c - low, h - c)
    prev_ret = lag(d, 1)
    out = {
        'candidate': side,
        'same3': same[:, -3:].sum(axis=1),
        'same5': same.sum(axis=1),
        'opposite5': (prior == -side[:, None]).sum(axis=1),
        'last_candidate': prior[:, -1] * side,
        'past_opportunities': n,
        'past_success': (n_right + 1) / (n + 5),
        'past_side_success': (n_success + 1) / (n_side + 5),
        'past_last_flip': count(d * prev_ret < 0, 5),
        'past_autocorr': ratio(rolling(d * prev_ret, 30).mean(axis=1), rolling(d**2, 30).mean(axis=1)),
        'gap': side * ratio(o - prev, atr),
        'gap_sign': side * rolling(np.sign(o - prev), 15).mean(axis=1),
        'wick_fraction': ratio(q, rng),
        'wick_depth': ratio(q, tick),
        'wick_break': ratio(np.where(side > 0, lag(low, 1) - low, h - lag(h, 1)), atr),
        'past_body': side * ratio(lag(body, 1), atr),
        'tick_freq': matches.mean(axis=1),
        'tick_span': ratio(rng, tick),
        'tick_margin': np.ceil(ratio(MIN_TURN_ATR * atr, tick) - 1e-8),
        'same_close': count(c == prev, 3),
        'range_vol': ratio(rolling(tr, 10).std(axis=1), atr),
        'vol_burst': ratio(v, rolling(lag(v, 1), 10).max(axis=1)),
        'vol_asym': side * ratio(rolling(v * np.sign(d), 3).sum(axis=1), rolling(v, 3).sum(axis=1)),
        'last_atr': ratio(tr, atr),
        'hour_utc': bars.timestamp.to_numpy() // 3_600_000 % 24,
    }
    return pd.DataFrame(out, index=bars.index, dtype='float32')


def past(day: int) -> pd.DataFrame:
    parts = []
    for d in (day - 1, day):
        if d in DAYS:
            part = pd.read_pickle(RAW / f'raw_{d}.pkl')
            parts.append(part.loc[part.timestamp >= midnight(day) - (HISTORY - 1) * MINUTE_MS])
    return pd.concat(parts).sort_values(['symbol', 'timestamp'], ignore_index=True)


def prepare_day(day: int) -> None:
    bars = past(day)
    assert bars.timestamp.max() < midnight(day) + DAY_MS
    table = pd.read_pickle(WORK / f'{day}.pkl')
    df = table.loc[table.side.ne(0), ['symbol', 'ts', 'side']]
    keys = pd.MultiIndex.from_frame(bars[['symbol', 'timestamp']])
    idx = keys.get_indexer(pd.MultiIndex.from_frame(df[['symbol', 'ts']]))
    assert (idx >= HISTORY - 1).all()
    ts = bars.timestamp.to_numpy()
    symbols = bars.symbol.to_numpy()
    edges = np.r_[True, (np.diff(ts) != MINUTE_MS) | (symbols[1:] != symbols[:-1])]
    assert not rolling(edges.astype(float), HISTORY - 1)[idx].any()
    x = path_features(bars).iloc[idx].reset_index(drop=True)
    np.testing.assert_array_equal(x.pop('candidate'), df.side)
    assert np.isfinite(x.to_numpy()).all()
    x['ts'] = df.ts.to_numpy()
    x['symbol'] = df.symbol.to_numpy()
    x.to_pickle(LOCAL / f'path_{day}.pkl')


def candidates(day: int, days: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    table = day_frame(day, days)
    n = int(table.turn.ne(9).sum())
    df = table.loc[table.side.ne(0)].reset_index(drop=True)
    x = pd.read_pickle(LOCAL / f'path_{day}.pkl')
    lo = midnight(min(days)) + (HISTORY - 1) * MINUTE_MS
    hi = midnight(max(days)) + DAY_MS - RADIUS * MINUTE_MS
    x = x.loc[(x.ts >= lo) & (x.ts < hi)].reset_index(drop=True)
    for col in ('ts', 'symbol'):
        assert x.pop(col).equals(df[col])
    return df, x, n


if __name__ == '__main__':
    LOCAL.mkdir(exist_ok=True, parents=True)
    for partition in FOLDS['late'].values():
        for day in partition:
            prepare_day(day)
            print(day, flush=True)
