"""October partitions with observed context on either side of UTC midnight."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from audit_rd import DAYS, WORK as RAW
from features import features, lag, rolling, ratio
from labels_v1 import HISTORY, MINUTE_MS, RADIUS, DAY_MS, label_bars
from prepare import CACHE, OUT, save
from signals64 import extra
from train import NAMES

DEST = OUT / 'continuous64'
WORK = CACHE / 'continuous64'
VERSION = '1.2.0'
LABEL_VERSION = '1.2.1'
PAST = (HISTORY - 1) * MINUTE_MS
FUTURE = RADIUS * MINUTE_MS


def midnight(day: int) -> int:
    return int(pd.Timestamp(f'2026-10-{day:02d}', tz='UTC').value // 1_000_000)


def support(day: int) -> pd.DataFrame:
    """At most the previous 63 and next 5 actual minutes per instrument."""
    start = midnight(day)
    parts = []
    for d in (day - 1, day, day + 1):
        if d in DAYS:
            frame = pd.read_pickle(RAW / f'raw_{d}.pkl')
            parts.append(frame.loc[frame.timestamp.between(start - PAST, start + DAY_MS + FUTURE - 1)])
    return pd.concat(parts).sort_values(['symbol', 'timestamp'], ignore_index=True)


def day_frame(day: int, days: list[int]) -> pd.DataFrame:
    table = pd.read_pickle(WORK / f'{day}.pkl')
    # No candle may be shared by two partitions, including normalization or label context.
    lo, hi = midnight(min(days)), midnight(max(days)) + DAY_MS
    return table.loc[(table.ts >= lo + PAST) & (table.ts + FUTURE < hi)].reset_index(drop=True)


MOMENTS = ['past_linear', 'past_sum', 'past_energy', 'flat_projection']


def past_moments(bars: pd.DataFrame) -> pd.DataFrame:
    """Observed terms of the centered 11-close OLS, in units of lagged log ATR."""
    h, low, c = np.log(bars[['high', 'low', 'close']].to_numpy(float)).T
    prev = lag(c, 1)
    scale = rolling(lag(np.maximum(h, prev) - np.minimum(low, prev), 1), 30).mean(axis=1)
    z = ratio(rolling(c, 6)[:, :5] - c[:, None], scale[:, None])
    linear = (z * np.arange(-5, 0)).sum(axis=1)
    total = z.sum(axis=1)
    energy = (z * z).sum(axis=1)
    residual = np.maximum(0, energy - total**2 / 11 - linear**2 / 110)
    t = ratio(3 * linear, np.sqrt(110 * residual))
    return pd.DataFrame(dict(zip(MOMENTS, [linear, total, energy, t])), index=bars.index).astype('float32')


def build(day: int) -> dict[str, Any]:
    bars = support(day)
    labels = label_bars(bars, cross_midnight=True)
    start = midnight(day)
    own = bars.timestamp.between(start, start + DAY_MS - 1).to_numpy()
    ts = bars.timestamp.to_numpy()
    symbol = bars.symbol.to_numpy()
    edges = np.r_[True, (np.diff(ts) != MINUTE_MS) | (symbol[1:] != symbol[:-1])]
    index = np.arange(len(ts))
    age = index - np.maximum.accumulate(np.where(edges, index, 0))
    ready = own & (age >= HISTORY - 1)
    idx = np.flatnonzero(own & labels.direction.notna().to_numpy())
    assert np.all(ready[idx]) and np.all(age[idx + RADIUS] == age[idx] + RADIUS)
    assert np.array_equal(labels.label_available_timestamp.iloc[idx].to_numpy(), ts[idx] + FUTURE + MINUTE_MS)
    # All retained rows have full past and future within one run.
    x = pd.concat(
        [
            features(bars).iloc[idx].astype('float32'),
            extra(bars, use_rd=False).iloc[idx],
            past_moments(bars).iloc[idx],
        ],
        axis=1,
    )
    assert np.isfinite(x.to_numpy()).all()
    c = bars.close.to_numpy()
    prev = lag(c, 1)
    tr = np.maximum(bars.high.to_numpy(), prev) - np.minimum(bars.low.to_numpy(), prev)
    x['scale'] = rolling(lag(tr, 1), 30).mean(axis=1)[idx]
    x['close'] = c[idx]
    x['ts'] = ts[idx]
    x['symbol'] = symbol[idx]
    for n in range(1, RADIUS + 1):
        x[f'next_{n}'] = c[idx + n]
    for task in ['direction', 'turn']:
        x[task] = labels[task].iloc[idx].to_numpy('int8', na_value=9)
    x['new_history'] = x.ts < start + PAST
    x['new_future'] = x.ts + FUTURE >= start + DAY_MS
    assert (x.side.eq(x.turn) | x.turn.isin([0, 9])).all()
    old = pd.read_pickle(CACHE / f'{day}.pkl')
    same = x.loc[~x.new_history & ~x.new_future]
    for col in ['ts', 'symbol', 'direction', 'turn', *NAMES]:
        np.testing.assert_array_equal(same[col].to_numpy(), old[col].to_numpy())
    x = x.sort_values(['ts', 'symbol'], ignore_index=True)
    x.to_pickle(WORK / f'{day}.pkl')
    return dict(
        ready=int(ready.sum()),
        cross=int((ready & (ts < start + PAST)).sum()),
        anchors=len(x),
        original=len(old),
        new_history=int(x.new_history.sum()),
        new_future=int(x.new_future.sum()),
        turn=int(x.turn.ne(9).sum()),
    )


if __name__ == '__main__':
    WORK.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    spec = json.loads((OUT.parent / 'label-definition.json').read_text())
    spec['version'] = LABEL_VERSION
    spec['status'] = 'Непрерывные минутные окна. Формулы меток версии 1.1.0 сохранены.'
    spec['implementation'] = 'labels_v1.label_bars(cross_midnight=True) and continuous_data.day_frame'
    spec['time']['boundaries'] = (
        'Смена инструмента, разрыв минутной сетки или граница выборок. Полночь UTC сама по себе ряд не разрывает.'
    )
    save(DEST / 'label-definition.json', spec)
    counts = {}
    for day in DAYS:
        counts[str(day)] = build(day)
        print(day, counts[str(day)]['anchors'])
    save(DEST / 'coverage.json', counts)
