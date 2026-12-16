"""Combine independent model probabilities, fitting only on later periods."""

from __future__ import annotations

from hashlib import sha256
from typing import Any
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from evaluate import confusion, scores
from evaluate_continuous import best_cut
from followup import event_metrics
from market_study import FOLDS
from prepare import save
from tf_bars import DEST, WORK, SHORT, TF
from tf_stack_data import INPUTS, partitions
from train import Float, Labels, THREADS


def load(fold: str, split: str, mode: str) -> pd.DataFrame:
    df = pd.read_pickle(WORK / f'{fold}_{split}_base.pkl')
    for size in SHORT:
        tag = TF[size]
        add = pd.read_pickle(WORK / f'{fold}_{split}_{tag}_{mode}.pkl')
        assert len(add) == len(df) and (add[tag + '_available'] <= df.issued).all()
        df = pd.concat([df, add], axis=1)
        df[tag + '_age'] = ((df.issued - add[tag + '_available']) / 60000).astype('float32')
    return df.dropna().reset_index(drop=True)


def inputs(method: str) -> list[str]:
    names = INPUTS.copy()
    if method == 'local_1m':
        return names
    return names + [f'{TF[k]}_{key}' for k in SHORT for key in INPUTS]


def combine(p: Float, w: float) -> Labels:
    return (np.argmax(p * np.array([1.0, w, 1.0]), axis=1) - 1).astype('int8')


def neutral_weight(y: Labels, p: Float) -> float:
    """Search a fine validation grid efficiently by counting class changes."""
    grid = np.arange(1, 401) * 0.005
    side = (p[:, 2] > p[:, 0]).astype('int8') * 2 - 1
    boundary = np.maximum(p[:, 0], p[:, 2]) / p[:, 1]
    bins = np.searchsorted(grid, boundary, side='right')
    cms = np.zeros((len(grid), 3, 3), dtype='int64')
    for actual in [-1, 0, 1]:
        for sign in [-1, 1]:
            mask = (y == actual) & (side == sign)
            change = np.bincount(bins[mask], minlength=len(grid) + 1).cumsum()[:-1]
            cms[:, actual + 1, 1] += change
            cms[:, actual + 1, sign + 1] = mask.sum() - change
    values = np.array([scores(cm)['macro_f1'] for cm in cms])
    selected = values.argmax()
    np.testing.assert_array_equal(cms[selected], confusion(y, combine(p, grid[selected])))
    return float(grid[selected])


def decision_stats(y: Labels, pred: Labels) -> dict[str, Any]:
    result = event_metrics(y, pred)
    result['missing'] = 1 - result['alarms'] / len(pred)
    result['opposite'] = int((pred * y == -1).sum())
    return result


def rule_score(df: pd.DataFrame, name: str) -> Float:
    d = (df.direction2 - df.direction0).to_numpy()
    t = (df.turn2 - df.turn0).to_numpy()
    if name == 'direction_only':
        return d
    if name == 'reverse_direction':
        return -d
    if name == 'turn_only':
        return t
    if name == 'rule':
        return d + 2 * t
    if name == 'multirule':
        return (
            d
            + 2 * t
            + (df['5m_direction2'] - df['5m_direction0'])
            + (df['15m_direction2'] - df['15m_direction0'])
        ).to_numpy() / 3
    raise ValueError(name)


def signed(z: Float, cut: float) -> Labels:
    return np.where(np.abs(z) >= cut, np.sign(z), 0).astype('int8')


def baselines(val: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    out = {}
    y = val.decision.to_numpy()
    for key in ('direction_only', 'reverse_direction', 'turn_only', 'rule', 'multirule'):
        s = rule_score(val, key)
        cut = max(np.arange(0.0, 1.0, 0.025), key=lambda v: scores(confusion(y, signed(s, v)))['macro_f1'])
        out[key] = dict(
            cut=float(cut), **decision_stats(test.decision.to_numpy(), signed(rule_score(test, key), cut))
        )
    out['none'] = decision_stats(test.decision.to_numpy(), np.zeros(len(test), dtype='int8'))
    return out


def fit(fold: str, mode: str) -> None:
    data = {part: load(fold, part, mode) for part in partitions(fold)}
    train, val, test = data.values()
    assert len(train) and len(val) and len(test)
    assert train.ts.max() + 5 * 60000 < val.ts.min() - 63 * 60000
    assert val.ts.max() + 5 * 60000 < test.ts.min() - 63 * 60000
    result: dict[str, Any] = dict(
        counts={k: len(df) for k, df in data.items()}, periods=partitions(fold), rules=baselines(val, test)
    )
    print(fold, mode, result['counts'])
    keep = test.side.ne(0).to_numpy()
    result['turn_base'] = dict(
        ap=float(
            average_precision_score(
                test.turn.abs().to_numpy()[keep], (test.turn0 + test.turn2).to_numpy()[keep]
            )
        )
    )
    for task in ('turn', 'decision'):
        binary = task == 'turn'
        a = train.side.ne(0) if binary else np.ones(len(train), dtype=bool)
        b = val.side.ne(0) if binary else np.ones(len(val), dtype=bool)
        c = keep if binary else np.ones(len(test), dtype=bool)
        y = train.loc[a, task].to_numpy()
        target = val[task].to_numpy()
        truth = test[task].to_numpy()
        result[task] = {}
        for method in ('local_1m', 'multi'):
            cols = inputs(method)
            model = CatBoostClassifier(
                iterations=65,
                depth=5,
                learning_rate=0.15,
                border_count=64,
                has_time=True,
                loss_function='Logloss' if binary else 'MultiClass',
                thread_count=THREADS,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(train.loc[a, cols], np.abs(y) if binary else y)
            path = DEST / f'{fold}_{mode}_{method}_{task}.cbm'
            model.save_model(str(path))
            model = CatBoostClassifier().load_model(str(path))
            v = model.predict_proba(val.loc[b, cols], thread_count=THREADS)
            p = model.predict_proba(test.loc[c, cols], thread_count=THREADS)
            m: dict[str, Any] = dict(sha256=sha256(path.read_bytes()).hexdigest(), features=cols)
            if binary:
                probs = np.zeros(len(val))
                probs[b] = v[:, 1]
                cut = best_cut(target, probs, np.arange(1, 150) * 0.005)
                conf = np.zeros(len(test))
                conf[c] = p[:, 1]
                pred = np.where(conf >= cut, test.side, 0).astype('int8')
                rare = float(np.quantile(probs, 0.99))
                m.update(
                    cut=cut,
                    rare=rare,
                    ap=float(average_precision_score(np.abs(truth[c]), p[:, 1])),
                    q99=event_metrics(truth, np.where(conf >= rare, test.side, 0).astype('int8')),
                    **event_metrics(truth, pred),
                )
            else:
                weight = neutral_weight(target, v)
                pred = combine(p, weight)
                m.update(weight=float(weight), **decision_stats(truth, pred))
            m['days'] = {}
            for day in test.day.unique():
                day_mask = test.day.to_numpy() == day
                if binary:
                    chosen = day_mask & c
                    m['days'][str(day)] = dict(
                        ap=float(average_precision_score(np.abs(truth[chosen]), conf[chosen])),
                        **event_metrics(truth[day_mask], pred[day_mask]),
                    )
                else:
                    m['days'][str(day)] = decision_stats(truth[day_mask], pred[day_mask])
            np.save(WORK / f'{fold}_{mode}_{method}_{task}.npy', pred)
            result[task][method] = m
            print(fold, mode, task, method, round(m.get('ap', m['macro_f1']), 6), round(m['event_f1'], 6))
    save(DEST / f'{fold}_{mode}_combined.json', result)


if __name__ == '__main__':
    for mode in ('short', 'full'):
        for fold in FOLDS:
            fit(fold, mode)
