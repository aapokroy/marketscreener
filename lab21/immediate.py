"""Instantaneous Turn at t. No input from earlier requests or from t+1."""

from __future__ import annotations

from hashlib import sha256
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from aligned_features import oriented
from ds64 import DSModel
from lab21.path import RESULT, candidates
from market_study import FOLDS
from prepare import save

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]
HEADS = ('direct', 'first', 'follow')
METHODS = ('deployed', 'veto3', 'direct', 'hurdle', 'average')


def train(fold: str) -> Record:
    days = FOLDS[fold]['train']
    parts = []
    for day in days:
        df, path, _ = candidates(day, days)
        x = pd.concat([oriented(df), path], axis=1)
        x['first'] = (df.next_1 - df.close) * df.side > 0
        x['truth'] = df.turn.eq(df.side)
        parts.append(x)
    data = pd.concat(parts, ignore_index=True)
    del parts
    truth, first = data.pop('truth'), data.pop('first')
    assert first[truth].all()
    print(fold, len(data), len(data.columns), flush=True)
    info: Record = {}
    for key in HEADS:
        model = CatBoostClassifier(
            iterations=120,
            depth=6,
            learning_rate=0.13,
            has_time=True,
            border_count=64,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        if key == 'follow':
            model.fit(data.loc[first], truth[first].astype('int8'))
        else:
            model.fit(data, (first if key == 'first' else truth).astype('int8'))
        location = RESULT / f'{fold}_{key}.cbm'
        model.save_model(str(location))
        info[key] = {
            'sha256': sha256(location.read_bytes()).hexdigest(),
            'n': int(first.sum()) if key == 'follow' else len(data),
        }
        print(fold, key, flush=True)
    return info


def scores(x: pd.DataFrame, prob: Float, heads: dict[str, CatBoostClassifier]) -> pd.DataFrame:
    if list(x) != heads['direct'].feature_names_ or not np.isfinite(x.to_numpy()).all():
        raise ValueError('invalid_design')
    p = {key: model.predict_proba(x, thread_count=2)[:, 1] for key, model in heads.items()}
    hurdle = p['first'] * p['follow']
    return pd.DataFrame(
        {
            'deployed': prob,
            'veto3': np.where(x.same3 == 0, prob, 0),
            'direct': p['direct'],
            'hurdle': hurdle,
            'average': (p['direct'] + hurdle + prob) / 3,
        }
    )


def predict(
    fold: str, split: str, base: DSModel, heads: dict[str, CatBoostClassifier]
) -> tuple[pd.DataFrame, dict[int, int]]:
    days = FOLDS[fold][split]
    rows = []
    sizes = {}
    for day in days:
        df, path, sizes[day] = candidates(day, days)
        x = oriented(df)
        prob = base.model.predict_proba(x, thread_count=2)[:, 1]
        estimate = scores(pd.concat([x, path], axis=1), prob, heads)
        assert df.turn.isin([0, 1, -1]).all() and (df.turn.eq(0) | df.turn.eq(df.side)).all()
        rows.append(estimate.assign(truth=df.turn.eq(df.side), day=day))
    return pd.concat(rows, ignore_index=True), sizes


def top(p: Float, count: int) -> float | None:
    if count <= 0 or count > np.count_nonzero(p > 0):
        return None
    return float(np.partition(p, -count)[-count])


def summarize(y: Mask, selected: Mask, n: int) -> Record:
    hits = int((y & selected).sum())
    alarms, events = int(selected.sum()), int(y.sum())
    return {
        'n': n,
        'events': events,
        'alarms': alarms,
        'hits': hits,
        'false_per_1000': 1000 * (alarms - hits) / n,
        'precision': hits / max(alarms, 1),
        'recall': hits / max(events, 1),
        'event_f1': 2 * hits / max(alarms + events, 1),
    }


def calibrate(val: pd.DataFrame, n: int, cut: float) -> Record:
    y = val.truth.to_numpy()
    budget = int(val.deployed.ge(cut).sum())
    result: Record = {}
    for name in METHODS:
        p = val[name].to_numpy()
        levels = {
            'matched': top(p, budget),
            'recall50': top(p[y], ceil(y.sum() / 2)),
            'rare': top(p, ceil(n * 0.05)),
        }
        if name == 'deployed':
            levels['matched'] = cut
        if name == 'veto3':
            levels['veto_fixed'] = cut
        result[name] = {
            k: {'cut': v, 'validation': summarize(y, p >= v, n)} if v is not None else None
            for k, v in levels.items()
        }
    return result


def assess(df: pd.DataFrame, sizes: dict[int, int], policies: Record) -> Record:
    y, n = df.truth.to_numpy(), sum(sizes.values())
    result: Record = {}
    for name in METHODS:
        p = df[name].to_numpy()
        entry = {'ap': float(average_precision_score(y, p)), 'brier': float(np.mean((y - p) ** 2))}
        for key, value in policies[name].items():
            if value is None:
                continue
            issued = p >= value['cut']
            entry[key] = summarize(y, issued, n)
            entry[key]['daily'] = {}
            for day, size in sizes.items():
                day_mask = df.day.to_numpy() == day
                entry[key]['daily'][str(day)] = summarize(y[day_mask], issued[day_mask], size)
        result[name] = entry
        print(name, entry['ap'], entry.get('matched', {}).get('event_f1'), flush=True)
    return result


def run(fold: str) -> Record:
    info = train(fold)
    base = DSModel('turn', aligned=True, fold=fold)
    heads = {key: CatBoostClassifier().load_model(str(RESULT / f'{fold}_{key}.cbm')) for key in HEADS}
    val, counts = predict(fold, 'validation', base, heads)
    policies = calibrate(val, sum(counts.values()), base.policy['cut'])
    metrics = {k: float(average_precision_score(val.truth, val[k])) for k in METHODS}
    selected = max(('deployed', 'direct', 'hurdle', 'average'), key=metrics.__getitem__)
    del val
    test, counts = predict(fold, 'test', base, heads)
    return {
        'version': base.version,
        'heads': info,
        'policies': policies,
        'validation_ap': metrics,
        'selected_by_validation_ap': selected,
        'test': assess(test, counts, policies),
    }


if __name__ == '__main__':
    RESULT.mkdir(exist_ok=True, parents=True)
    save(RESULT / 'immediate.json', {fold: run(fold) for fold in FOLDS})
