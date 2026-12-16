"""Closed-window models. Each confirmation model only sees surviving candidates."""

from __future__ import annotations

from hashlib import sha256
from time import monotonic

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from continuous_data import DEST, MOMENTS, VERSION, WORK, day_frame
from fit_signals64 import columns
from labels_v1 import MIN_TURN_ATR
from market_study import FOLDS
from prepare import save
from train import NAMES, THREADS, Labels

DIRECTIONS = ('direction', 'direction_ols')
TURNS = tuple(f'turn_{d}' for d in range(4))
MODELS = (*TURNS, *DIRECTIONS)


def design(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, Labels]:
    """Return selected inputs and the eligible side. Zero means deterministically NO_TURN."""
    if name in DIRECTIONS:
        return df[NAMES if name == 'direction' else [*NAMES, *MOMENTS]], np.ones(len(df), dtype='int8')
    if name not in TURNS:
        raise ValueError(name)
    delay = int(name[-1])
    names = columns(list(df), 'PVS')
    side = df.side.to_numpy(dtype='int8', copy=True)
    if not delay:
        return df.loc[side != 0, names], side
    # Full 63-difference feature no longer fits at the earlier anchor.
    names.remove('s_step')
    right = df[[f'next_{n}' for n in range(1, delay + 1)]].to_numpy()
    move = (right - df.close.to_numpy()[:, None]) * side[:, None]
    side[move.min(axis=1) <= 0] = 0
    valid = side != 0
    x = df.loc[valid, names].copy()
    scale = df.scale.to_numpy()[valid]
    z = move[valid] / scale[:, None]
    x['bounce_last'] = z[:, -1].astype('float32')
    x['reached'] = (move[valid].max(axis=1) >= MIN_TURN_ATR * scale).astype('float32')
    if delay > 1:
        x['bounce_min'] = z.min(axis=1).astype('float32')
        x['bounce_max'] = z.max(axis=1).astype('float32')
    return x, side


def training_data(days: list[int], name: str) -> tuple[pd.DataFrame, Labels]:
    parts, targets = [], []
    for day in days:
        df = day_frame(day, days)
        assert df.ts.is_monotonic_increasing
        x, side = design(df, name)
        if name in TURNS:
            y = df.turn.to_numpy()
            assert np.all((np.abs(y) != 1) | (side == y)) and np.all(y[side != 0] != 9)
            targets.append(np.abs(y[side != 0]))
        else:
            targets.append(df.direction.to_numpy())
        parts.append(x)
    return pd.concat(parts, ignore_index=True), np.concatenate(targets)


def fit(fold: str, name: str) -> None:
    start = monotonic()
    days = FOLDS[fold]['train']
    x, y = training_data(days, name)
    model = CatBoostClassifier(
        iterations=90,
        depth=6,
        learning_rate=0.16,
        border_count=64,
        has_time=True,
        loss_function='Logloss' if name in TURNS else 'MultiClass',
        thread_count=THREADS,
        allow_writing_files=False,
        verbose=False,
    )
    print('fit', fold, name, x.shape)
    model.fit(x, y)
    path = DEST / f'{fold}_{name}.cbm'
    model.save_model(str(path))
    restored = CatBoostClassifier().load_model(str(path))
    np.testing.assert_allclose(model.predict_proba(x.iloc[:200]), restored.predict_proba(x.iloc[:200]))
    save(
        path.with_suffix('.json'),
        dict(
            name=name,
            fold=fold,
            train=days,
            version=VERSION,
            n=len(y),
            sha256=sha256(path.read_bytes()).hexdigest(),
            params=model.get_params(),
            columns=list(x),
            classes=model.classes_.tolist(),
            importance=dict(zip(list(x), model.feature_importances_.tolist())),
        ),
    )
    del x, y, model
    for split in ('validation', 'test'):
        subset = FOLDS[fold][split]
        for day in subset:
            frame = day_frame(day, subset)
            x, side = design(frame, name)
            assert list(x) == restored.feature_names_
            pred = restored.predict_proba(x, thread_count=THREADS)
            if name in TURNS:
                p = np.zeros(len(frame))
                p[side != 0] = pred[:, 1]
                assert np.all((frame.turn.abs() != 1) | (frame.turn == side))
            else:
                p = pred
            np.save(WORK / f'{fold}_{name}_{day}.npy', p)
    print(fold, name, 'seconds', round(monotonic() - start, 1))


if __name__ == '__main__':
    for key in ('late', 'early'):
        for variant in MODELS:
            fit(key, variant)
