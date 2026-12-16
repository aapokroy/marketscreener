"""Closed-window features. Longest dependency is 63 differences, including the last."""

from __future__ import annotations

import numpy as np
import pandas as pd

from audit_rd import DAYS, WORK
from features import Float, lag, ratio, rolling
from labels_v1 import MIN_TURN_ATR
from prepare import CACHE


def position(x: Float, n: int) -> Float:
    w = rolling(x, n)
    lo, hi = w.min(axis=1), w.max(axis=1)
    return ratio(2 * x - hi - lo, hi - lo)


def rd_features(rd: Float, c: Float) -> dict[str, Float]:
    dr = rd - lag(rd, 1)
    rd_scale = rolling(np.abs(dr), 30).mean(axis=1)
    block = {
        'rd_level': rd,
        'rd_abs': np.abs(rd),
        'rd_step': dr,
        'rd_speed': ratio(dr, rd_scale),
        'rd_accel': ratio(dr - lag(dr, 1), rd_scale),
        'rd_scale': rd_scale,
    }
    for n in (5, 20):
        rd_pos = position(rd, n + 1)
        block.update(
            {
                f'rd_delta{n}': ratio(rd - lag(rd, n), rd_scale),
                f'rd_pos{n}': rd_pos,
                f'rd_div{n}': position(c, n + 1) - rd_pos,
            }
        )
    return block


def extra(bars: pd.DataFrame, *, use_rd: bool = True) -> pd.DataFrame:
    """Only keep anchors with 64 contiguous minutes. No cumulative or expanding statistics."""
    o, h, low, c, v = bars[['open', 'high', 'low', 'close', 'volume']].to_numpy(float).T
    prev = lag(c, 1)
    tr = np.maximum(h, prev) - np.minimum(low, prev)
    scale = rolling(lag(tr, 1), 30).mean(axis=1)
    left = rolling(prev, 5)
    lo, hi = left.min(axis=1), left.max(axis=1)
    up = (c <= lo) & (hi - c >= MIN_TURN_ATR * scale)
    down = (c >= hi) & (c - lo >= MIN_TURN_ATR * scale)
    side = np.where(scale > 0, up.astype('int8') - down.astype('int8'), 0)
    ret = c - prev
    span = h - low
    loc = ratio(2 * c - h - low, span)
    size = np.abs(ret)
    nonzero = np.where(size > 0, size, np.inf)
    step = rolling(nonzero, 63).min(axis=1)
    rvol = np.log1p(ratio(v, rolling(v, 5).mean(axis=1)))
    out = {
        'side': side,
        **(rd_features(bars.rd_value.to_numpy(float), c) if use_rd else {}),
        'v_recent': rvol,
        'v_jump': rvol - lag(rvol, 1),
        'v_empty': (v == 0).astype(float),
        'v_time': np.where(
            rolling(v, 30).max(axis=1) > 0, rolling((v > 0).astype(float), 30)[:, ::-1].argmax(axis=1), 30
        ),
        's_gap': ratio(o - prev, scale),
        's_loc': loc,
        's_body': ratio(c - o, span),
        's_step': ratio(np.where(np.isfinite(step), step, 0), scale),
        's_overlap': ratio(np.maximum(0, np.minimum(h, lag(h, 1)) - np.maximum(low, lag(low, 1))), span),
        's_accel': ratio(ret - lag(ret, 1), scale),
        's_last_share': ratio(size, rolling(size, 5).sum(axis=1)),
        's_ties': (left == c[:, None]).sum(axis=1),
        's_range3': ratio(rolling(tr, 3).mean(axis=1), scale),
        's_age_min': left[:, ::-1].argmin(axis=1),
        's_age_max': left[:, ::-1].argmax(axis=1),
        's_alt': rolling(np.sign(ret) * np.sign(lag(ret, 1)), 30).mean(axis=1),
        's_prev_loc': lag(loc, 1),
        's_micro': ratio(rolling(np.abs(o - prev), 15).mean(axis=1), scale),
    }
    for n in (5, 20):
        vol = rolling(v, n).sum(axis=1)
        out.update(
            {
                f'v_flow{n}': ratio(rolling(v * np.sign(ret), n).sum(axis=1), vol),
                f'v_loc{n}': ratio(rolling(v * loc, n).sum(axis=1), vol),
                f'v_conc{n}': ratio(rolling(v, n).max(axis=1), vol),
                f'v_ratio{n}': ratio(vol, rolling(v, 60).sum(axis=1)),
                f's_span{n}': ratio(rolling(h, n).max(axis=1) - rolling(low, n).min(axis=1), scale),
                f's_flat{n}': rolling((size == 0).astype(float), n).mean(axis=1),
            }
        )
    return pd.DataFrame(out, index=bars.index).astype('float32')


def build() -> None:
    for day in DAYS:
        raw = pd.read_pickle(WORK / f'raw_{day}.pkl')
        x = extra(raw).loc[raw.anchor].reset_index(drop=True)
        assert np.isfinite(x.to_numpy()).all()
        df = pd.read_pickle(CACHE / f'{day}.pkl')
        events = df.turn.abs() == 1
        assert x.side[events].eq(df.turn[events]).all()
        x.to_pickle(WORK / f'extra_{day}.pkl')
        print(day, int(events.sum()), int(x.side.ne(0).sum()))


if __name__ == '__main__':
    build()
