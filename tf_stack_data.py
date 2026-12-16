"""Point-in-time prediction features, never using forecasts from fitted rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuous_data import WORK as BASE, day_frame, midnight, PAST, FUTURE
from labels_v1 import MINUTE_MS, DAY_MS
from market_study import FOLDS
from tf_bars import TF, SHORT, WORK

INPUTS = ['direction0', 'direction2', 'turn0', 'turn2']


def partitions(fold: str) -> dict[str, list[int]]:
    split = FOLDS[fold]
    val = split['validation']
    n = 2 if fold in ('early', 'w1', 'w3') else 3
    assert split['train'][-1] < val[0] < val[n] < split['test'][0]
    return {'fit': val[:n], 'tune': val[n:], 'test': split['test']}


def build(fold: str) -> None:
    parts = partitions(fold)
    for split, days in parts.items():
        lo, hi = midnight(days[0]), midnight(days[-1]) + DAY_MS
        outer = FOLDS[fold]['test' if split == 'test' else 'validation']
        full = []
        for day in days:
            df = day_frame(day, outer)
            p = np.load(BASE / f'{fold}_direction_ols_{day}.npy')
            t = np.load(BASE / f'{fold}_turn_0_{day}.npy')
            frame = df[['symbol', 'ts', 'turn', 'side', 'direction']].copy()
            frame['day'] = day
            frame['decision'] = np.where(
                df.next_5 - df.close >= df.scale, 1, np.where(df.close - df.next_5 >= df.scale, -1, 0)
            ).astype('int8')
            frame['direction0'] = p[:, 0]
            frame['direction2'] = p[:, 2]
            frame['turn0'] = np.where(df.side == -1, t, 0.0)
            frame['turn2'] = np.where(df.side == 1, t, 0.0)
            frame['issued'] = df.ts + MINUTE_MS
            mask = (df.ts >= lo + PAST) & (df.ts + FUTURE < hi) & (df.scale > 0)
            assert df.turn.ne(9).equals(df.scale.gt(0))
            full.append(frame.loc[mask])
        data = pd.concat(full, ignore_index=True)
        assert data.ts.is_monotonic_increasing
        data[INPUTS] = data[INPUTS].astype('float32')
        data.to_pickle(WORK / f'{fold}_{split}_base.pkl')
        print(fold, split, len(data), data.decision.value_counts().to_dict())
    for mode in ['short', 'full']:
        for size, n in SHORT.items():
            tag = TF[size]
            path = WORK / f'{fold}_{tag}_{mode}.pkl'
            bank = pd.read_pickle(path).set_index(['symbol', 'available'])[INPUTS]
            assert bank.index.is_unique
            step = size * MINUTE_MS
            for split, days in parts.items():
                data = pd.read_pickle(WORK / f'{fold}_{split}_base.pkl')
                close = data.issued // step * step
                history = close - (n if mode == 'short' else 64) * step
                available = history >= midnight(days[0])
                if mode == 'short':
                    assert (history >= data.ts - PAST).all() and available.all()
                lookup = pd.MultiIndex.from_arrays([data.symbol, close])
                aligned = bank.reindex(lookup).reset_index(drop=True)
                aligned.loc[~available] = np.nan
                if mode == 'short':
                    assert aligned.notna().all().all()
                aligned = aligned.astype('float32').add_prefix(tag + '_')
                aligned[tag + '_available'] = close
                aligned.to_pickle(WORK / f'{fold}_{split}_{tag}_{mode}.pkl')


if __name__ == '__main__':
    for key in FOLDS:
        build(key)
