"""Oriented features and clock phase. Compare to the deployed t-only model."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from aligned_features import oriented
from continuous_data import DEST, WORK, day_frame
from evaluate_continuous import best_cut
from followup import event_metrics
from market_study import FOLDS
from prepare import save
from train import Float

OUT = DEST.parent / 'delivery'


def assess(fold: str, split: str, model: CatBoostClassifier, policies: dict[str, Any]) -> dict[str, Any]:
    days = FOLDS[fold][split]
    rows = []
    for day in days:
        df = day_frame(day, days)
        part = df[['turn', 'side']].copy()
        part['day'] = day
        part['base'] = np.load(WORK / f'{fold}_turn_0_{day}.npy')
        part['aligned'] = 0.0
        eligible = df.side.ne(0)
        part.loc[eligible, 'aligned'] = model.predict_proba(oriented(df[eligible]), thread_count=2)[:, 1]
        rows.append(part[part.turn.ne(9)])
    frame = pd.concat(rows, ignore_index=True)
    y = frame.turn.to_numpy()
    side = frame.side.to_numpy(dtype='int8')
    valid = side != 0
    assert np.all((y == 0) | (side == y))
    out: dict[str, Any] = {}
    for method in ('base', 'aligned'):
        p: Float = frame[method].to_numpy()
        if split == 'validation':
            policies[method] = dict(
                cut=best_cut(y, p, np.arange(1, 200) * 0.005),
                rare=float(np.quantile(p, 0.99)),
            )
        if split == 'validation':
            policies[method]['matched'] = float(
                np.quantile(p, 1 - (frame.base >= policies['base']['cut']).mean())
            )
        policy = policies[method]
        pred = np.where(p >= policy['cut'], side, 0)
        rare = np.where(p >= policy['rare'], side, 0)
        stats = event_metrics(y, pred)
        stats['ap_candidates'] = float(average_precision_score(abs(y[valid]), p[valid]))
        stats['brier_candidates'] = float(np.mean((abs(y[valid]) - p[valid]) ** 2))
        stats['rare'] = event_metrics(y, rare)
        stats['matched'] = event_metrics(y, np.where(p >= policy['matched'], side, 0))
        print(
            policy['matched'],
            *(stats['matched'][k] for k in ('event_f1', 'precision_events', 'false_per_1000')),
        )
        stats['by_day'] = {}
        for day in days:
            mask = frame.day.to_numpy() == day
            stats['by_day'][str(day)] = event_metrics(y[mask], pred[mask])
        out[method] = stats
        print(
            fold,
            split,
            method,
            stats['event_f1'],
            stats['ap_candidates'],
            stats['rare']['precision_events'],
        )
    return out


def export(fold: str, report: dict[str, Any]) -> None:
    path = OUT / f'{fold}_candidate.cbm'
    model = CatBoostClassifier().load_model(str(path))
    save(
        path.with_suffix('.json'),
        dict(
            name='turn_aligned',
            version='1.3.0',
            fold=fold,
            train=FOLDS[fold]['train'],
            validation=FOLDS[fold]['validation'],
            n=report['n_train'],
            columns=model.feature_names_,
            sha256=sha256(path.read_bytes()).hexdigest(),
            policy=dict(cut=report['policies']['aligned']['matched']),
            selection='match turn_0 validation frequency, no test recalibration',
        ),
    )


def fit(fold: str) -> None:
    days = FOLDS[fold]['train']
    parts = []
    for day in days:
        df = day_frame(day, days)
        sub = df.loc[df.side.ne(0)]
        parts.append(oriented(sub).assign(target=sub.turn.abs()))
        del sub, df
    train = pd.concat(parts, ignore_index=True)
    del parts
    y = train.pop('target')
    assert set(y.unique()) == {0, 1}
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
    print(fold, len(y))
    model.fit(train, y)
    del train
    path = OUT / f'{fold}_candidate.cbm'
    model.save_model(str(path))
    report: dict[str, Any] = {'policies': {}, 'n_train': len(y)}
    for split in ('validation', 'test'):
        report[split] = assess(fold, split, model, report['policies'])
    assert (
        report['policies']['base']['cut']
        == json.loads((DEST / f'{fold}_policy.json').read_text())['turn_0']['cut']
    )
    export(fold, report)
    save(OUT / 'reports' / f'{fold}_candidate.json', report)


if __name__ == '__main__':
    (OUT / 'reports').mkdir(parents=True, exist_ok=True)
    for key in FOLDS:
        fit(key)
