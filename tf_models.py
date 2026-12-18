"""Higher-timeframe controls and short local models with the same 1.2.0 labels."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from continuous_data import midnight, past_moments
from evaluate import confusion, rule, scores
from features import features, lag, ratio, rolling
from followup import direction_metrics, event_metrics
from labels_v1 import DAY_MS, HISTORY, MINUTE_MS, RADIUS, _run_values
from market_study import FOLDS
from prepare import save
from tf_bars import DEST, SHORT, TF, WORK
from train import THREADS, predict, threshold


def compact(bars: pd.DataFrame, n: int) -> pd.DataFrame:
    """Consume n complete higher bars. Returns indexed timestamps at their right edges."""
    o, h, low, c, v = bars[['open', 'high', 'low', 'close', 'volume']].to_numpy(float).T
    span = h - low
    scale = rolling(span, n).mean(axis=1)
    out = {
        'atr_like': scale / c,
        'body': ratio(c - o, scale),
        'range': ratio(span, scale),
        'location': ratio(2 * c - h - low, span),
        'upper': ratio(h - np.maximum(o, c), scale),
        'lower': ratio(np.minimum(o, c) - low, scale),
        'flow': ratio(v, rolling(v, n).mean(axis=1)),
        'zero_volume': rolling((v == 0).astype(float), n).mean(axis=1),
    }
    total_volume = rolling(v, n).sum(axis=1)
    for k in sorted({2, 3, n, min(6, n)}):
        w = rolling(c, k)
        out[f'step_{k}'] = ratio(c - lag(c, k - 1), scale)
        out[f'low_{k}'] = ratio(c - w.min(axis=1), scale)
        out[f'high_{k}'] = ratio(c - w.max(axis=1), scale)
        out[f'gross_{k}'] = ratio(np.abs(np.diff(w, axis=1)).sum(axis=1), scale)
        out[f'volume_{k}'] = ratio(rolling(v, k).sum(axis=1), total_volume)
    return pd.DataFrame(out, index=bars.index).astype('float32')


def panel(size: int) -> pd.DataFrame:
    bars = pd.read_pickle(WORK / f'{TF[size]}.pkl')
    bars = bars.loc[bars.complete].reset_index(drop=True)
    boundary = bars.symbol.ne(bars.symbol.shift()) | bars.start.diff().ne(size * MINUTE_MS)
    bars['run'] = boundary.cumsum()
    bars['age'] = bars.groupby('run', sort=False).cumcount() + 1
    y = np.full((len(bars), 2), 9, dtype='int8')
    start = np.flatnonzero(boundary)
    for a, b in zip(start, np.r_[start[1:], len(bars)], strict=True):
        if b - a < HISTORY + RADIUS:
            continue
        raw = bars.iloc[a:b][['high', 'low', 'close']].to_numpy(float)
        labels = _run_values(raw)[:, :2]
        y[a + HISTORY - 1 : b - RADIUS] = np.nan_to_num(labels, nan=9).astype('int8')
    bars['direction'], bars['turn'] = y.T
    bars['label_available'] = pd.array(
        np.where(y[:, 0] != 9, bars.available + RADIUS * size * MINUTE_MS, np.nan), dtype='Int64'
    )
    bars[['symbol', 'start', 'available', 'label_available', 'age', 'direction', 'turn']].replace(
        {'direction': {9: np.nan}, 'turn': {9: np.nan}}
    ).to_csv(
        DEST / f'{TF[size]}_labels.csv.gz', index=False, compression={'method': 'gzip', 'compresslevel': 1}
    )
    return bars


def eligible(bars: pd.DataFrame, size: int, days: list[int]) -> pd.Series:
    begin, end = midnight(min(days)), midnight(max(days)) + DAY_MS
    return (
        (bars.direction != 9)
        & (bars.available - HISTORY * size * MINUTE_MS >= begin)
        & (bars.available + RADIUS * size * MINUTE_MS <= end)
    )


def evaluate(size: int) -> None:
    tf = TF[size]
    bars = panel(size)
    info: dict[str, Any] = {}
    for fold, split in FOLDS.items():
        counts = {}
        for key, days in split.items():
            part = bars[eligible(bars, size, days)]
            counts[key] = dict(
                n=len(part),
                turn=int(part.turn.ne(9).sum()),
                unique_times=int(part.available.nunique()),
                disjoint=int(((part.groupby('run').size() + 68) // 69).sum()),
            )
        info[fold] = dict(counts=counts)
    save(DEST / f'{tf}_metrics.json', info)
    print(tf, {f: [r['n'] for r in v['counts'].values()] for f, v in info.items()})
    if not any(all(c['n'] for c in fold['counts'].values()) for fold in info.values()):
        return
    for mode, n in [('short', SHORT[size]), ('full', 64)] if size in SHORT else [('full', 64)]:
        x = (
            compact(bars, n)
            if mode == 'short'
            else pd.concat([features(bars), past_moments(bars)], axis=1).astype('float32')
        )
        ready = bars.age.ge(n)
        assert np.isfinite(x.loc[ready].to_numpy()).all()
        for fold, split in FOLDS.items():
            if not info[fold]['counts']['train']['n'] or not info[fold]['counts']['test']['n']:
                continue
            out = bars.loc[ready, ['symbol', 'available']].copy()
            metrics = {}
            for task in ('direction', 'turn'):
                ix = {
                    k: bars.index[eligible(bars, size, d) & bars[task].ne(9)].to_numpy()
                    for k, d in split.items()
                }
                train_idx = ix['train']
                train_idx = train_idx[np.argsort(bars.available.to_numpy()[train_idx], kind='stable')]
                model = CatBoostClassifier(
                    iterations=90,
                    depth=6,
                    learning_rate=0.16,
                    border_count=64,
                    has_time=True,
                    loss_function='MultiClass',
                    thread_count=THREADS,
                    allow_writing_files=False,
                    verbose=False,
                )
                model.fit(x.iloc[train_idx], bars[task].to_numpy()[train_idx])
                assert list(model.classes_) == [-1, 0, 1]
                path = DEST / f'{fold}_{tf}_{mode}_{task}.cbm'
                model.save_model(str(path))
                restored = CatBoostClassifier().load_model(str(path))
                p = restored.predict_proba(x.loc[ready], thread_count=THREADS)
                out[[task + str(i) for i in range(3)]] = p
                prob = pd.DataFrame(p, index=out.index)
                val, test = ix['validation'], ix['test']
                y = bars[task].to_numpy()[test]
                cutoff = None
                if task == 'turn':
                    if len(val):
                        cutoff, _ = threshold(bars.turn.to_numpy()[val], prob.loc[val].to_numpy())
                    else:
                        cutoff = info['early'][mode]['turn']['cut']
                        info[fold]['threshold_source'] = 'early validation, fixed before late test'
                preds = predict(prob.loc[test].to_numpy(), cutoff)
                t = bars.iloc[test]
                ids = np.cumsum(
                    (t.symbol.ne(t.symbol.shift()) | t.start.diff().ne(size * MINUTE_MS)).to_numpy()
                )
                score = event_metrics(y, preds) if task == 'turn' else direction_metrics(y, preds, ids)
                metrics[task] = dict(
                    model=score,
                    majority=scores(confusion(y, np.zeros_like(y))),
                    cut=cutoff,
                    history=n,
                    features=list(x),
                    sha256=sha256(path.read_bytes()).hexdigest(),
                )
                if mode == 'full':
                    baseline = rule(
                        x.iloc[test],
                        ids,
                        'extremum' if task == 'turn' else 'momentum',
                        0.65 if task == 'turn' else 1.0,
                    )
                    metrics[task]['rule'] = scores(confusion(y, baseline))
            out.to_pickle(WORK / f'{fold}_{tf}_{mode}.pkl')
            info[fold][mode] = metrics
            save(DEST / f'{tf}_metrics.json', info)
            print(
                fold,
                tf,
                mode,
                round(metrics['direction']['model']['macro_f1'], 4),
                round(metrics['turn']['model']['event_f1'], 4),
            )


if __name__ == '__main__':
    for size in [1440, 240, 60, 15, 5]:
        evaluate(size)
