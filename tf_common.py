"""Pair metrics at identical UTC closes and on identical symbols across timeframes."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from continuous_data import DEST as ORIGINAL, WORK as BASE, day_frame, midnight
from evaluate import confusion, scores
from labels_v1 import DAY_MS, MINUTE_MS
from market_study import FOLDS
from prepare import save
from tf_bars import DEST, WORK, TF
from train import predict


def minute(fold: str) -> pd.DataFrame:
    days = FOLDS[fold]['test']
    parts = []
    cut = json.loads((ORIGINAL / f'{fold}_policy.json').read_text())['turn_0']['cut']
    for d in days:
        df = day_frame(d, days)
        out = df[['symbol', 'direction', 'turn', 'side']].copy()
        out['available'] = df.ts + MINUTE_MS
        p = np.load(BASE / f'{fold}_turn_0_{d}.npy')
        out['pred_turn'] = np.where(p >= cut, out.side, 0).astype('int8')
        parts.append(out)
    data = pd.concat(parts, ignore_index=True).sort_values(['symbol', 'available'], ignore_index=True)
    data['pred_direction'] = np.load(BASE / f'{fold}_stable.npy')
    return data.loc[data.turn.ne(9)].set_index(['symbol', 'available'])


def higher(fold: str, size: int) -> pd.DataFrame:
    days = FOLDS[fold]['test']
    tf = TF[size]
    labels = pd.read_csv(
        DEST / f'{tf}_labels.csv.gz',
        dtype={'symbol': str},
        keep_default_na=False,
        na_values={'turn': [''], 'direction': ['']},
    )
    support = (labels.available - 64 * size * MINUTE_MS >= midnight(min(days))) & (
        labels.available + 5 * size * MINUTE_MS <= midnight(max(days)) + DAY_MS
    )
    table = labels.loc[support & labels.turn.notna()].set_index(['symbol', 'available'])
    prob = (
        pd.read_pickle(WORK / f'{fold}_{tf}_full.pkl').set_index(['symbol', 'available']).loc[table.index]
    )
    info = json.loads((DEST / f'{tf}_metrics.json').read_text())[fold]['full']
    for task in ('direction', 'turn'):
        table['pred_' + task] = predict(
            prob[[task + str(i) for i in range(3)]].to_numpy(), info[task]['cut']
        )
        table[task] = table[task].astype('int8')
    return table


def run(fold: str) -> None:
    tables = {1: minute(fold)}
    result = {}
    common = tables[1].index
    for size in (5, 15, 60):
        tables[size] = higher(fold, size)
        common = common.intersection(tables[size].index)
        entry = {}
        for n, table in tables.items():
            use = table.loc[common]
            entry[str(n)] = {
                task: scores(confusion(use[task].to_numpy(), use['pred_' + task].to_numpy()))
                for task in ['direction', 'turn']
            }
        result[str(size)] = dict(
            n=len(common), times=common.get_level_values('available').nunique(), metrics=entry
        )
        print(
            fold,
            size,
            len(common),
            result[str(size)]['times'],
            [
                (n, round(m['direction']['macro_f1'], 3), round(m['turn']['event_f1'], 3))
                for n, m in entry.items()
            ],
        )
    save(DEST / f'{fold}_paired.json', result)


if __name__ == '__main__':
    for key in FOLDS:
        run(key)
