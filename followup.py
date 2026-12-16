"""Frozen validation choices followed by two time-separated evaluation blocks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from evaluate import confusion, details, scores, contiguous
from market_study import FOLDS, STUDY, WORK
from prepare import CACHE, save
from train import Labels, Float, predict, threshold

Summary = dict[str, Any]
Runs = NDArray[np.int64]


def load(fold: str, split: str, task: str) -> tuple[Labels, Runs, Runs, dict[str, Float]]:
    days = FOLDS[fold][split]
    frames = []
    for day in days:
        df = pd.read_pickle(CACHE / f'{day}.pkl')
        frames.append(df.loc[df[task] != 9, [task, 'run', 'ts']].assign(day=day))
    frame = pd.concat(frames, ignore_index=True)
    probs = {}
    for method, suffix in [('base', f'{task}_0'), ('peers', f'{task}_1'), ('gru', 'gru')]:
        if method == 'gru' and task == 'turn':
            continue
        p = np.concatenate([np.load(WORK / f'{fold}_{suffix}_{day}.npy') for day in days])
        assert p.shape == (len(frame), 3) and np.isfinite(p).all()
        probs[method] = p
    return frame[task].to_numpy(), contiguous(frame), frame.day.to_numpy(), probs


def smooth(p: Float, ids: Runs, method: str, value: float) -> Labels:
    # Advance the independent sequences in parallel, one closed minute at a time.
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    sizes = np.diff(np.r_[start, len(ids)])
    result = np.empty(len(ids), dtype='int8')
    state = p[start].copy()
    previous = state.argmax(axis=1)
    result[start] = previous - 1
    for offset in range(1, sizes.max()):
        rows = np.flatnonzero(offset < sizes)
        idx = start[rows] + offset
        current = p[idx]
        if method == 'ema':
            state[rows] = value * current + (1 - value) * state[rows]
            choice = state[rows].argmax(axis=1)
        elif method == 'margin':
            best = current.argmax(axis=1)
            k = np.arange(len(idx))
            keep = current[k, best] - current[k, previous[rows]] <= value
            choice = np.where(keep, previous[rows], best)
            previous[rows] = choice
        else:
            raise ValueError(method)
        result[idx] = choice - 1
    return result


def direction_metrics(y: Labels, pred: Labels, ids: Runs) -> Summary:
    stats = details(y, pred, ids, 'direction')
    m = scores(confusion(y, pred))
    m.pop('event_f1')
    return dict(
        **m,
        **stats,
        mean_length=len(y) / stats['segments'],
        unmatched_per_1000=stats['unmatched'] * 1000 / len(y),
        switch_per_1000=stats['switches'] * 1000 / len(y),
        onset_coverage=stats['reached'] / max(1, stats['true_switches']),
        onset_lag=stats['wait'] / max(1, stats['reached']),
    )


def direction(fold: str) -> None:
    y, ids, _, probs = load(fold, 'validation', 'direction')
    candidates = []
    for method, values in [
        ('ema', [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]),
        ('margin', [0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25]),
    ]:
        for v in values:
            pred = smooth(probs['base'], ids, method, v)
            candidates.append(dict(method=method, value=v, **direction_metrics(y, pred, ids)))
    base = direction_metrics(y, predict(probs['base'], None), ids)
    chosen = {}
    for method in ['ema', 'margin']:
        viable = [
            item
            for item in candidates
            if item['method'] == method and item['macro_f1'] >= base['macro_f1'] - 0.01
        ]
        if viable:
            chosen[method] = min(viable, key=lambda a: a['unmatched_per_1000'])['value']
    peer_grid = []
    for margin in [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15]:
        pred = smooth(probs['peers'], ids, 'margin', margin)
        peer_grid.append(dict(value=margin, **direction_metrics(y, pred, ids)))
    feasible = [row for row in peer_grid if row['macro_f1'] >= base['macro_f1']]
    if feasible:
        chosen['peers_margin'] = min(feasible, key=lambda row: row['unmatched_per_1000'])['value']
    save(
        STUDY / f'{fold}_smoothing.json',
        dict(base=base, selected=chosen, grid=candidates, peer_grid=peer_grid),
    )
    y, ids, days, probs = load(fold, 'test', 'direction')
    preds = {name: predict(p, None) for name, p in probs.items()}
    for method, v in chosen.items():
        if method == 'peers_margin':
            preds[method] = smooth(probs['peers'], ids, 'margin', v)
        else:
            preds[method] = smooth(probs['base'], ids, method, v)
    output = {}
    for name, pred in preds.items():
        metrics = direction_metrics(y, pred, ids)
        metrics['days'] = {}
        for d in np.unique(days):
            mask = days == d
            runs = ids[mask]
            metrics['days'][str(d)] = direction_metrics(y[mask], pred[mask], runs - runs[0] + 1)
        output[name] = metrics
        print(
            fold,
            name,
            *(
                round(metrics[k], 4)
                for k in ('macro_f1', 'unmatched_per_1000', 'onset_coverage', 'onset_lag')
            ),
        )
    save(STUDY / f'{fold}_direction.json', output)


def event_metrics(y: Labels, pred: Labels) -> Summary:
    m = scores(confusion(y, pred))
    hits = int(((y != 0) & (y == pred)).sum())
    alarms = int(np.count_nonzero(pred))
    events = int(np.count_nonzero(y))
    return dict(
        **m,
        hits=hits,
        alarms=alarms,
        events=events,
        precision_events=hits / alarms if alarms else None,
        recall_events=hits / events if events else None,
        alerts_per_1000=1000 * alarms / len(y),
        false_per_1000=1000 * (alarms - hits) / len(y),
    )


def turns(fold: str) -> None:
    y, _, _, probs = load(fold, 'validation', 'turn')
    cutoffs = {}
    for method, p in probs.items():
        conf = np.maximum(p[:, 0], p[:, 2])
        best, _ = threshold(y, p)
        levels = {'max_f1': best, 'p50': 0.5}
        for quantile in [0.9, 0.99, 0.999]:
            levels[f'q{quantile}'] = float(np.quantile(conf, quantile))
        cutoffs[method] = levels
    save(STUDY / f'{fold}_cutoffs.json', cutoffs)
    y, _, days, probs = load(fold, 'test', 'turn')
    output = {}
    for method, p in probs.items():
        output[method] = {}
        for key, cut in cutoffs[method].items():
            pred = predict(p, cut)
            m = event_metrics(y, pred)
            m['threshold'] = cut
            m['days'] = {str(d): event_metrics(y[days == d], pred[days == d]) for d in np.unique(days)}
            output[method][key] = m
            print(
                fold,
                method,
                key,
                *(
                    round(m[k], 5) if m[k] is not None else None
                    for k in (
                        'threshold',
                        'precision_events',
                        'recall_events',
                        'event_f1',
                        'alerts_per_1000',
                    )
                ),
            )
    save(STUDY / f'{fold}_turn.json', output)


if __name__ == '__main__':
    for fold in FOLDS:
        direction(fold)
        turns(fold)
