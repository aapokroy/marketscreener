"""Fixed ablations of binary candidate confirmation models at event time t."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from audit_rd import WORK, DEST
from market_study import FOLDS
from prepare import CACHE, save
from train import NAMES, THREADS

BASIC_VOLUME = ['volume_ratio', 'zero_volume']
VARIANTS = ('P', 'PV0', 'PV', 'PS', 'PR', 'PVS', 'PVR', 'PSR', 'PVSR')


def columns(names: list[str], variant: str) -> list[str]:
    result = [k for k in NAMES if k not in BASIC_VOLUME] + ['side']
    if 'V' in variant:
        result.extend(BASIC_VOLUME)
    for token, prefix in [('V', 'v_'), ('S', 's_'), ('R', 'rd_')]:
        if token in variant and variant != 'PV0':
            result.extend(k for k in names if k.startswith(prefix))
    return result


def candidates(day: int) -> pd.DataFrame:
    df = pd.read_pickle(CACHE / f'{day}.pkl')
    x = pd.read_pickle(WORK / f'extra_{day}.pkl')
    keep = x.side.ne(0)
    assert df.turn[keep].ne(9).all() and (df.turn.abs().eq(1) <= keep).all()
    return pd.concat([df.loc[keep, [*NAMES, 'turn']], x.loc[keep]], axis=1).reset_index(drop=True)


def fit(fold: str) -> None:
    splits = FOLDS[fold]
    train = pd.concat([candidates(day) for day in splits['train']], ignore_index=True)
    y = train.pop('turn').abs().to_numpy()
    print(fold, len(y), y.mean())
    models = {}
    for variant in VARIANTS:
        start = time.monotonic()
        names = columns(list(train), variant)
        model = CatBoostClassifier(
            iterations=90,
            depth=6,
            learning_rate=0.16,
            border_count=64,
            loss_function='Logloss',
            thread_count=THREADS,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(train[names], y)
        assert list(model.classes_) == [0, 1]
        path = DEST / f'{fold}_{variant}.cbm'
        model.save_model(str(path))
        restored = CatBoostClassifier().load_model(str(path))
        models[variant] = restored
        assert names == restored.feature_names_
        save(
            path.with_suffix('.json'),
            dict(
                columns=names,
                importance=dict(zip(names, model.feature_importances_.tolist())),
                train_days=splits['train'],
                train_n=len(y),
                params=model.get_params(),
            ),
        )
        print(fold, variant, len(names), round(time.monotonic() - start, 1))
    del train
    for day in splits['validation'] + splits['test']:
        x = candidates(day)
        preds = {
            variant: model.predict_proba(x[model.feature_names_], thread_count=THREADS)[:, 1]
            for variant, model in models.items()
        }
        np.savez(WORK / f'{fold}_scores_{day}.npz', **preds)


if __name__ == '__main__':
    for key in FOLDS:
        fit(key)
