"""Matched comparison on continuous windows with disjoint raw support across splits."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray

from audit_rd import DEST as OLD
from continuous_data import DEST, WORK, day_frame
from evaluate import contiguous, confusion, scores
from fit_continuous import DIRECTIONS, TURNS, design
from followup import direction_metrics, event_metrics
from market_study import FOLDS, model_path
from prepare import save
from train import Float, Labels, NAMES, THREADS, predict

Mask = NDArray[np.bool_]


def load(fold: str, split: str) -> pd.DataFrame:
    days = FOLDS[fold][split]
    frames = []
    if split == 'test':
        old_dir = CatBoostClassifier().load_model(str(model_path(fold, 'direction', False)))
        old_turn = CatBoostClassifier().load_model(str(OLD / f'{fold}_PVS.cbm'))
    for day in days:
        df = day_frame(day, days)
        record = df[
            ['symbol', 'ts', 'direction', 'turn', 'new_history', 'new_future', 'side', 'mom_5']
        ].copy()
        if split == 'test':
            record['old_dir'] = predict(old_dir.predict_proba(df[NAMES], thread_count=THREADS), None)
            x, side = design(df, 'turn_0')
            record['old_turn'] = 0.0
            record.loc[side != 0, 'old_turn'] = old_turn.predict_proba(
                x[old_turn.feature_names_], thread_count=THREADS
            )[:, 1]
        record['day'] = day
        for name in DIRECTIONS:
            p = np.load(WORK / f'{fold}_{name}_{day}.npy')
            assert p.shape == (len(df), 3)
            record[[name + str(i) for i in range(3)]] = p
        for delay, name in enumerate(TURNS):
            p = np.load(WORK / f'{fold}_{name}_{day}.npy')
            assert len(p) == len(df) and np.isfinite(p).all()
            record[name] = p
            if delay:
                right = df[[f'next_{j}' for j in range(1, delay + 1)]].to_numpy()
                movement = (right - df.close.to_numpy()[:, None]) * df.side.to_numpy()[:, None]
                scale = df.scale.to_numpy()
                strength = np.divide(movement.max(axis=1), scale, out=np.zeros(len(df)), where=scale > 0)
                record['rule_' + name] = np.where(movement.min(axis=1) > 0, strength, 0.0)
            else:
                record['rule_' + name] = df.side.abs()
        frames.append(record)
    out = pd.concat(frames, ignore_index=True).sort_values(['symbol', 'ts'], ignore_index=True)
    out['run'] = pd.factorize(out.symbol)[0]
    return out


def best_cut(y: Labels, p: Float, grid: Float) -> float:
    idx = np.searchsorted(grid, p, side='right')
    alarms = np.bincount(idx, minlength=len(grid) + 1)[::-1].cumsum()[::-1][1:]
    hits = np.bincount(idx[y != 0], minlength=len(grid) + 1)[::-1].cumsum()[::-1][1:]
    f1 = 2 * hits / (alarms + np.count_nonzero(y))
    return float(grid[np.argmax(f1)])


def direction_class(p: Float, weight: float) -> Labels:
    return (np.argmax(p * np.array([1.0, weight, 1.0]), axis=1) - 1).astype('int8')


def tune(fold: str) -> dict[str, Any]:
    frame = load(fold, 'validation')
    y = frame.direction.to_numpy()
    policy: dict[str, Any] = {}
    for name in DIRECTIONS:
        p = frame[[name + str(i) for i in range(3)]].to_numpy()
        grid = []
        for w in np.arange(80, 121, 2) / 100:
            metric = scores(confusion(y, direction_class(p, w)))
            grid.append(dict(weight=float(w), macro_f1=metric['macro_f1']))
        policy[name] = max(grid, key=lambda r: r['macro_f1'])
    policy['chosen'] = max(DIRECTIONS, key=lambda k: policy[k]['macro_f1'])
    turn = frame.loc[frame.turn.ne(9)]
    y = turn.turn.to_numpy()
    for delay, name in enumerate(TURNS):
        p = turn[name].to_numpy()
        rule = turn['rule_' + name].to_numpy()
        assert np.all(turn.side.to_numpy()[y != 0] == y[y != 0]) and np.all(p[y != 0] > 0)
        policy[name] = dict(
            cut=best_cut(y, p, np.arange(1, 200) * 0.005),
            rare=float(np.quantile(p, 0.99)),
            rule=best_cut(y, rule, np.arange(1, 66) * 0.01) if delay else 1.0,
        )
    save(DEST / f'{fold}_policy.json', policy)
    return policy


def groups(df: pd.DataFrame) -> dict[str, Mask]:
    a, b = df.new_history.to_numpy(), df.new_future.to_numpy()
    result = dict(all=np.ones(len(df), dtype=bool), original=~(a | b), crossing=a, confirmed_tomorrow=b)
    result.update({str(day): df.day.to_numpy() == day for day in df.day.unique()})
    return result


def evaluate(fold: str) -> None:
    policy = tune(fold)
    df = load(fold, 'test')
    direction = df.direction.to_numpy()
    masks = groups(df)
    outputs: dict[str, Any] = {}
    pred = {
        'old': df.old_dir.to_numpy(),
        'momentum': np.where(df.mom_5.abs() >= 1, np.sign(df.mom_5), 0).astype('int8'),
        'majority': np.zeros(len(df), dtype='int8'),
    }
    for name in DIRECTIONS:
        p = df[[name + str(i) for i in range(3)]].to_numpy()
        pred[name + '_raw'] = direction_class(p, 1.0)
        pred[name] = direction_class(p, policy[name]['weight'])
    for key, mask in masks.items():
        ids = contiguous(df.loc[mask])
        outputs[key] = {
            name: direction_metrics(direction[mask], values[mask], ids) for name, values in pred.items()
        }
    save(DEST / f'{fold}_direction_metrics.json', outputs)
    print(fold, policy['chosen'], {k: round(m['macro_f1'], 5) for k, m in outputs['all'].items()})
    turn = df.loc[df.turn.ne(9)]
    side = turn.side.to_numpy(dtype='int8')
    y = turn.turn.to_numpy()
    old_cut = json.loads((OLD / f'{fold}_thresholds.json').read_text())['PVS']['f1']
    calls = dict(old=np.where(turn.old_turn >= old_cut, side, 0).astype('int8'), majority=np.zeros_like(y))
    for name in TURNS:
        for key in ['cut', 'rule', 'rare']:
            score = turn['rule_' + name if key == 'rule' else name].to_numpy()
            calls[name + '_' + key] = np.where(score >= policy[name][key], side, 0).astype('int8')
    metrics = {}
    for key, mask in groups(turn).items():
        metrics[key] = {name: event_metrics(y[mask], pred[mask]) for name, pred in calls.items()}
    for name in TURNS:
        print(
            fold, name, *[round(metrics['all'][name + '_' + key]['event_f1'], 5) for key in ['rule', 'cut']]
        )
    save(DEST / f'{fold}_turn_metrics.json', metrics)


if __name__ == '__main__':
    for key in ['late', 'early']:
        evaluate(key)
