"""Fit independent 1m models. Choose decision cutoffs on validation only."""

from __future__ import annotations

import json
import sys
from hashlib import sha256

import catboost as cb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from features import confirmation
from prepare import ART, CACHE, OUT, REPORTS, SPLITS, save

Float = NDArray[np.floating]
Labels = NDArray[np.int8]
THREADS = 6
NAMES = json.loads((OUT / 'feature-schema.json').read_text())['columns']
SMALL = [
    'mom_1',
    'mom_3',
    'mom_5',
    'mom_10',
    'slope_6',
    'slope_11',
    'r2_6',
    'r2_11',
    'from_high_5',
    'from_low_5',
]
GRID = np.arange(0.05, 0.56, 0.025)


def inputs(frame: pd.DataFrame, delay: int, small: bool = False) -> pd.DataFrame:
    x = frame[SMALL if small else NAMES].copy()
    if delay:
        rhs = frame[[f'next_{i}' for i in range(1, delay + 1)]].to_numpy()
        for key, values in confirmation(frame.close.to_numpy(), frame.scale.to_numpy(), rhs).items():
            x[key] = values.astype('float32')
    return x


def load_set(split: str, task: str, delay: int, small: bool) -> tuple[pd.DataFrame, Labels]:
    parts, targets = [], []
    for day in SPLITS[split]:
        df = pd.read_pickle(CACHE / f'{day}.pkl')
        df = df.loc[df[task].ne(9)]
        parts.append(inputs(df, delay, small))
        targets.append(df[task].to_numpy())
    return pd.concat(parts, ignore_index=True), np.concatenate(targets)


def threshold(y: Labels, p: Float) -> tuple[float, list[dict[str, float]]]:
    sign = np.where(p[:, 2] > p[:, 0], 1, -1)
    conf = np.maximum(p[:, 0], p[:, 2])
    curve = []
    events = np.count_nonzero(y)
    correct = sign == y
    for level in GRID:
        active = conf >= level
        tp = np.count_nonzero(active & correct)
        f1 = 2 * tp / (events + np.count_nonzero(active))
        curve.append(dict(threshold=float(level), event_f1=float(f1)))
    return max(curve, key=lambda row: row['event_f1'])['threshold'], curve


def predict(p: Float, level: float | None) -> Labels:
    if level is None:
        return (np.argmax(p, axis=1) - 1).astype('int8')
    sign = np.where(p[:, 2] > p[:, 0], 1, -1)
    return np.where(np.maximum(p[:, 0], p[:, 2]) >= level, sign, 0).astype('int8')


def fit(task: str, delay: int, small: bool) -> None:
    name = f'{task}_{delay}' + ('_small' if small else '')
    print('Training', name, flush=True)
    x, y = load_set('train', task, delay, small)
    model = cb.CatBoostClassifier(
        iterations=90,
        depth=6,
        learning_rate=0.16,
        border_count=64,
        loss_function='MultiClass',
        thread_count=THREADS,
        allow_writing_files=False,
        verbose=30,
    )
    model.fit(x, y)
    assert list(model.classes_) == [-1, 0, 1]
    del x
    xv, yv = load_set('validation', task, delay, small)
    proba = model.predict_proba(xv, thread_count=THREADS)
    level = None
    if task == 'turn':
        level, curve = threshold(yv, proba)
        save(REPORTS / f'validation_{name}.json', curve)
    model.save_model(str(ART / f'{name}.cbm'))
    restored = cb.CatBoostClassifier()
    restored.load_model(str(ART / f'{name}.cbm'))
    np.testing.assert_allclose(restored.predict_proba(xv.iloc[:200]), proba[:200])
    save(
        ART / f'{name}.json',
        dict(
            task=task,
            delay=delay,
            columns=model.feature_names_,
            classes=[-1, 0, 1],
            threshold=level,
            train_size=len(y),
            validation_size=len(yv),
            catboost=cb.__version__,
            params=model.get_params(),
            importance=dict(
                sorted(
                    zip(model.feature_names_, model.feature_importances_.tolist()), key=lambda kv: -kv[1]
                )
            ),
        ),
    )
    print(name, 'ready', level, flush=True)


def manifest() -> None:
    files = sorted(ART.glob('*.cbm'))
    save(
        OUT / 'model-manifest.json',
        {
            'timeframe': '1m',
            'dataset_sha256': json.loads((OUT / 'dataset-manifest.json').read_text())['sha256'],
            'label_version': json.loads((OUT.parent / 'label-definition.json').read_text())['version'],
            'feature_version': json.loads((OUT / 'feature-schema.json').read_text())['version'],
            'models': [
                {
                    'file': f'artifacts/{file.name}',
                    'sha256': sha256(file.read_bytes()).hexdigest(),
                    'metadata': f'artifacts/{file.stem}.json',
                }
                for file in files
            ],
        },
    )


if __name__ == '__main__':
    for task, delay, small in [
        ('direction', 0, False),
        ('turn', 0, False),
        *[('turn', d, False) for d in range(1, 5)],
        ('direction', 0, True),
        ('turn', 0, True),
    ]:
        if len(sys.argv) == 1 or f'{task}_{delay}' + ('_small' if small else '') in sys.argv[1:]:
            fit(task, delay, small)
    manifest()
