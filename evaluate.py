"""Validation-only rule selection, exact and one-minute test metrics."""

from __future__ import annotations

from collections import defaultdict
import json
from typing import Any

import catboost as cb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from prepare import ART, CACHE, REPORTS, SPLITS, save
from train import inputs, predict, THREADS, Labels

Runs = NDArray[np.int64]
Metrics = dict[str, Any]
CounterData = dict[str, int]


def confusion(y: Labels, pred: Labels) -> Runs:
    return np.bincount(3 * (y + 1) + (pred + 1), minlength=9).reshape(3, 3)


def scores(cm: Runs) -> Metrics:
    tp = cm.diagonal()
    n, m = cm.sum(axis=1), cm.sum(axis=0)
    f1 = 2 * tp / np.maximum(n + m, 1)
    return dict(
        matrix=cm.tolist(),
        n=int(n.sum()),
        macro_f1=float(f1.mean()),
        precision=(tp / np.maximum(m, 1)).tolist(),
        recall=(tp / np.maximum(n, 1)).tolist(),
        f1=f1.tolist(),
        accuracy=float(tp.sum() / n.sum()),
        event_f1=float(2 * (tp[0] + tp[2]) / max(n[0] + n[2] + m[0] + m[2], 1)),
    )


def contiguous(df: pd.DataFrame) -> Runs:
    ts = df.ts.to_numpy()
    run = df.run.to_numpy()
    return np.cumsum(np.r_[True, (np.diff(ts) != 60_000) | (np.diff(run) != 0)])


def changes(y: Labels, ids: Runs) -> NDArray[np.bool_]:
    return np.r_[False, (y[1:] != y[:-1]) & (ids[1:] == ids[:-1])]


def details(y: Labels, pred: Labels, ids: Runs, task: str) -> CounterData:
    if task == 'turn':
        # True events of the same sign are at least six bars apart.
        # The +/-1 windows are disjoint, so each event can claim at most one signal.
        exact = (y != 0) & (pred == y)
        neighbors = ids[:-1] == ids[1:]
        early = np.r_[False, neighbors & (pred[:-1] == y[1:])]
        late = np.r_[neighbors & (pred[1:] == y[:-1]), False]
        fuzzy = (y != 0) & (exact | early | late)
        return dict(
            hits_1=int(fuzzy.sum()),
            events=int(np.count_nonzero(y)),
            alarms=int(np.count_nonzero(pred)),
            hits=int(exact.sum()),
        )
    actual, called = changes(y, ids), changes(pred, ids)
    linked = actual & (pred == y)
    adjacent = ids[1:] == ids[:-1]
    linked[:-1] |= adjacent & actual[1:] & (pred[:-1] == y[1:])
    linked[1:] |= adjacent & actual[:-1] & (pred[1:] == y[:-1])
    # First correct state within the new true segment, capped at three minutes.
    boundaries = np.cumsum(actual | np.r_[True, np.diff(ids) != 0])
    starts = np.flatnonzero(actual)
    hits = 0
    wait = 0
    for lag in range(4):
        starts = starts[starts + lag < len(y)]
        starts = starts[boundaries[starts + lag] == boundaries[starts]]
        ok = pred[starts + lag] == y[starts]
        hits += int(ok.sum())
        wait += int(ok.sum()) * lag
        starts = starts[~ok]
    return dict(
        switches=int(called.sum()),
        unmatched=int((called & ~linked).sum()),
        true_switches=int(actual.sum()),
        segments=int(called.sum() + ids[-1]),
        reached=hits,
        wait=wait,
    )


def directional_change(df: pd.DataFrame, ids: Runs, threshold: float) -> Labels:
    """Emit on confirmation, without backdating to a previous extremum."""
    result = np.zeros(len(df), dtype='int8')
    state = 0
    for i, (p, scale) in enumerate(zip(df.close.to_numpy(), df.scale.to_numpy(), strict=True)):
        if i == 0 or ids[i] != ids[i - 1]:
            bottom = top = p
            state = 0
            continue
        top = max(top, p)
        bottom = min(bottom, p)
        if state <= 0 and p - bottom >= threshold * scale:
            state = 1
            result[i] = 1
            top = p
        elif state >= 0 and top - p >= threshold * scale:
            state = -1
            result[i] = -1
            bottom = p
    return result


def rule(df: pd.DataFrame, ids: Runs, method: str, cut: float) -> Labels:
    if method == 'majority':
        return np.zeros(len(df), dtype='int8')
    if method in ('ols', 'ols6', 'sma', 'momentum'):
        col = {'ols': 'slope_11', 'ols6': 'slope_6', 'sma': 'ma_gap', 'momentum': 'mom_5'}[method]
        value = df[col].to_numpy()
        valid = np.abs(value) >= cut
        if method == 'ols6':
            valid &= df.r2_6.to_numpy() >= 0.5
        if method == 'ols':
            valid &= df.r2_11.to_numpy() >= 4 / 13
        return np.where(valid, np.sign(value), 0).astype('int8')
    if method == 'dc':
        return directional_change(df, ids, cut)
    low = df.from_low_5.to_numpy()
    high = df.from_high_5.to_numpy()
    if method.startswith('partial_'):
        delay = int(method.split('_')[1])
        right = df[[f'next_{i}' for i in range(1, delay + 1)]].to_numpy()
        close = df.close.to_numpy()
        scale = df.scale.to_numpy()
        up = (
            (low <= 0)
            & (high <= -0.65)
            & (right.min(axis=1) > close)
            & (right.max(axis=1) - close >= cut * scale)
        )
        down = (
            (high >= 0)
            & (low >= 0.65)
            & (right.max(axis=1) < close)
            & (close - right.min(axis=1) >= cut * scale)
        )
        return up.astype('int8') - down.astype('int8')
    up = (low <= 0) & (high <= -cut)
    down = (high >= 0) & (low >= cut)
    if method == 'bounce':
        step = (df.next_1.to_numpy() - df.close.to_numpy()) / df.scale.to_numpy()
        up &= step >= 0.25
        down &= step <= -0.25
    return up.astype('int8') - down.astype('int8')


GRIDS = {
    'direction': {
        'majority': [0.0],
        'ols': [0.5, 1.0, 1.5, 2.0],
        'ols6': [0.25, 0.5, 0.75, 1.0, 1.5],
        'sma': [0.25, 0.5, 0.75, 1.0],
        'momentum': [0.5, 1.0, 1.5, 2.0],
    },
    'turn': {
        'majority': [0.0],
        'extremum': [0.65, 1.0, 1.5, 2.0],
        'dc': [0.65, 1.0, 1.5],
        'bounce': [0.65, 1.0, 1.5, 2.0],
        **{f'partial_{d}': [0.0, 0.25, 0.5, 0.65] for d in range(1, 5)},
    },
}


def select_rules() -> dict[str, dict[str, float]]:
    selected = {}
    for task, grid in GRIDS.items():
        matrices = {
            (name, cut): np.zeros((3, 3), dtype='int64') for name, levels in grid.items() for cut in levels
        }
        for day in SPLITS['validation']:
            df = pd.read_pickle(CACHE / f'{day}.pkl')
            df = df[df[task] != 9]
            ids = contiguous(df)
            y = df[task].to_numpy()
            for (name, cut), cm in matrices.items():
                cm += confusion(y, rule(df, ids, name, cut))
        metric = 'macro_f1' if task == 'direction' else 'event_f1'
        selected[task] = {
            name: max(levels, key=lambda v: scores(matrices[name, v])[metric])
            for name, levels in grid.items()
        }
        save(
            REPORTS / f'validation_rules_{task}.json',
            [dict(method=k, cut=cut, score=scores(m)[metric]) for (k, cut), m in matrices.items()],
        )
    save(ART / 'rules.json', selected)
    return selected


def evaluate() -> None:
    selected = select_rules()
    print('Validation thresholds', selected)
    for task in ['direction', 'turn']:
        models = {}
        for file in sorted(ART.glob(f'{task}_*.cbm')):
            model = cb.CatBoostClassifier()
            model.load_model(str(file))
            info = json.loads(file.with_suffix('.json').read_text())
            models[file.stem] = (model, info)
        assert len(models) == (2 if task == 'direction' else 6)
        matrices: dict[str, Runs] = defaultdict(lambda: np.zeros((3, 3), dtype='int64'))
        stats: dict[str, CounterData] = defaultdict(lambda: defaultdict(int))
        daily = []
        for day in SPLITS['test']:
            df = pd.read_pickle(CACHE / f'{day}.pkl')
            df = df[df[task] != 9]
            ids = contiguous(df)
            y = df[task].to_numpy()
            predictions = {name: rule(df, ids, name, cut) for name, cut in selected[task].items()}
            for name, (model, info) in models.items():
                x = inputs(df, info['delay'], name.endswith('_small'))
                assert list(x) == info['columns']
                proba = model.predict_proba(x, thread_count=THREADS)
                predictions[name] = predict(proba, info['threshold'])
            for name, pred in predictions.items():
                cm = confusion(y, pred)
                matrices[name] += cm
                per_day = scores(cm)
                extra = details(y, pred, ids, task)
                for k, v in extra.items():
                    stats[name][k] += v
                daily.append(dict(day=day, model=name, **per_day, **extra))
            print(task, day, 'done')
        report = {}
        for name, cm in matrices.items():
            m = scores(cm)
            extra = stats[name]
            if task == 'turn':
                h, r, n = extra['hits'], extra['events'], extra['alarms']
                m.update(
                    event_precision=h / n if n else None,
                    event_recall=h / r,
                    f1_tol1=2 * extra['hits_1'] / (r + n),
                    miss_rate=1 - h / r,
                    false_per_1000=1000 * (n - h) / m['n'],
                )
            else:
                m.pop('event_f1')
                m.update(
                    mean_state=m['n'] / extra['segments'],
                    switch_per_1000=1000 * extra['switches'] / m['n'],
                    false_switch_per_1000=1000 * extra['unmatched'] / m['n'],
                    onset_coverage=extra['reached'] / extra['true_switches'],
                    onset_lag=extra['wait'] / extra['reached'] if extra['reached'] else None,
                )
            report[name] = dict(**m, **extra)
        save(REPORTS / f'{task}.json', report)
        save(REPORTS / f'{task}_by_day.json', daily)


if __name__ == '__main__':
    evaluate()
