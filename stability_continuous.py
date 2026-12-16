"""Local hysteresis using only the four full score vectors available in 64 bars."""

from __future__ import annotations

import json
from typing import Any
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.lib.stride_tricks import sliding_window_view
from continuous_data import DEST, WORK, day_frame, past_moments, support
from evaluate import contiguous
from features import _computed
from followup import direction_metrics
from market_study import FOLDS
from prepare import save
from train import Float, Labels
from window64 import local_direction


def decide(seq: Float, weight: float, margin: float) -> Labels:
    weighted = seq * np.array([1.0, weight, 1.0])
    if margin == 0:
        return local_direction(weighted, 'raw', 0.0)
    weighted /= weighted.sum(axis=-1, keepdims=True)
    return local_direction(weighted, 'margin', margin)


def replay(fold: str, split: str, name: str) -> tuple[pd.DataFrame, Float]:
    model = CatBoostClassifier().load_model(str(DEST / f'{fold}_{name}.cbm'))
    parts = []
    days = FOLDS[fold][split]
    for day in days:
        frame = day_frame(day, days)[['symbol', 'ts', 'direction', 'new_history']]
        frame[['p0', 'p1', 'p2']] = np.load(WORK / f'{fold}_{name}_{day}.npy')
        parts.append(frame.assign(day=day))
    frame = pd.concat(parts, ignore_index=True).sort_values(['symbol', 'ts'], ignore_index=True)
    frame['run'] = pd.factorize(frame.symbol)[0]
    ids = contiguous(frame)
    starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    anchors = frame.iloc[starts]
    prefix = np.empty((len(starts), 3, 3))
    for day in anchors.day.unique():
        rows = np.flatnonzero(anchors.day.to_numpy() == day)
        begin = anchors.iloc[rows]
        bars = support(day)
        ix = pd.MultiIndex.from_arrays([bars.symbol, bars.timestamp])
        loc = ix.get_indexer(pd.MultiIndex.from_arrays([begin.symbol, begin.ts]))
        assert np.all(loc >= 63)
        warm = bars.iloc[(loc[:, None] + np.arange(-63, 1)).ravel()].reset_index(drop=True)
        assert (np.diff(warm.timestamp.to_numpy().reshape(-1, 64), axis=1) == 60000).all()
        x = pd.concat([_computed(warm, 0), past_moments(warm)], axis=1)[model.feature_names_]
        x = x.loc[np.arange(len(x)) % 64 >= 60].astype('float32')
        proba = model.predict_proba(x, thread_count=4).reshape(-1, 4, 3)
        np.testing.assert_allclose(proba[:, -1], begin[['p0', 'p1', 'p2']].to_numpy(), rtol=1e-11)
        prefix[rows] = proba[:, :3]
    offset = np.arange(len(frame)) + ids * 3
    full = np.empty((len(frame) + 3 * len(starts), 3))
    full[offset] = frame[['p0', 'p1', 'p2']].to_numpy()
    full[offset[starts, None] - np.array([3, 2, 1])] = prefix
    return frame, sliding_window_view(full, 4, axis=0).swapaxes(1, 2)[offset - 3]


def compare(fold: str) -> None:
    policy = json.loads((DEST / f'{fold}_policy.json').read_text())
    name = policy['chosen']
    w = policy[name]['weight']
    frame, seq = replay(fold, 'validation', name)
    ids = contiguous(frame)
    grid: list[dict[str, Any]] = []
    for margin in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1]:
        pred = decide(seq, w, margin)
        grid.append(dict(margin=margin, **direction_metrics(frame.direction.to_numpy(), pred, ids)))
    feasible = [
        item
        for item in grid
        if item['macro_f1'] >= grid[0]['macro_f1'] - 0.001
        and item['onset_coverage'] >= grid[0]['onset_coverage'] - 0.02
    ]
    chosen = min(feasible, key=lambda x: x['unmatched_per_1000'])['margin']
    del frame, seq
    frame, seq = replay(fold, 'test', name)
    preds = decide(seq, w, chosen)
    np.save(WORK / f'{fold}_stable.npy', preds)
    test = {}
    for key, mask in [
        ('all', np.ones(len(frame), dtype=bool)),
        ('crossing', frame.new_history.to_numpy()),
        *[(str(day), frame.day.to_numpy() == day) for day in FOLDS[fold]['test']],
    ]:
        test[key] = direction_metrics(
            frame.direction.to_numpy()[mask], preds[mask], contiguous(frame.loc[mask])
        )
    save(DEST / f'{fold}_stability.json', dict(name=name, weight=w, margin=chosen, grid=grid, test=test))
    print(fold, chosen, *[test['all'][k] for k in ['macro_f1', 'unmatched_per_1000', 'onset_coverage']])


if __name__ == '__main__':
    for fold in FOLDS:
        compare(fold)
