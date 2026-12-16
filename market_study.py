"""Two fixed temporal folds and market-wide features from closed peer bars."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from prepare import ART, CACHE, OUT, SPLITS, save
from train import NAMES, THREADS

STUDY = OUT / 'followup'
WORK = CACHE / 'followup'
FOLDS = {
    'early': {'train': list(range(1, 9)), 'validation': [9, 10, 11], 'test': [12, 13, 14, 15]},
    'late': SPLITS,
}


def peer_features(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Rows are UTC minutes. Exclude the current instrument from each statistic."""
    output = {}
    log_prices = np.log(close)
    for n in (1, 5, 15):
        returns = log_prices.diff(n)
        returns = returns.where(close.rolling(n + 1).count().eq(n + 1))
        count = returns.notna().sum(axis=1)
        for key, data in [('mean', returns), ('breadth', np.sign(returns)), ('abs', returns.abs())]:
            sums = data.sum(axis=1)
            values = data.fillna(0).rsub(sums, axis=0)
            peers = returns.notna().astype(int).rsub(count, axis=0)
            output[f'peer_{key}_{n}'] = values.div(peers.where(peers > 0))
    return output


def market_snapshot(z: ZipFile, day: int, lag: int = 0) -> pd.DataFrame:
    date = f'2026-10-{day:02d}'
    series = {}
    for name in z.namelist():
        if f'/{date}/' in name and name.endswith('.csv'):
            f = pd.read_csv(BytesIO(z.read(name)), usecols=['timestamp', 'close'])
            series[Path(name).stem] = f.set_index('timestamp').close
    start = pd.Timestamp(date, tz='UTC').value // 1_000_000
    full = pd.DataFrame(series, index=start + np.arange(1440) * 60000)
    sample = pd.read_pickle(CACHE / f'{day}.pkl')
    rows = full.index.get_indexer(sample.ts)
    cols = full.columns.get_indexer(sample.symbol)
    assert (rows >= 0).all() and (cols >= 0).all()
    np.testing.assert_array_equal(full.to_numpy()[rows, cols], sample.close)
    assert (rows >= lag).all()
    return pd.DataFrame(
        {k: v.to_numpy()[rows - lag, cols] for k, v in peer_features(full).items()}, dtype='float32'
    )


def context(archive: Path) -> None:
    meta = json.loads((OUT / 'dataset-manifest.json').read_text())
    if sha256(archive.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Dataset hash differs from previous experiment')
    with ZipFile(archive) as z:
        for day in sum(SPLITS.values(), []):
            x = market_snapshot(z, day)
            x.to_pickle(WORK / f'context_{day}.pkl')
    print('Peer data ready')


def model_path(fold: str, task: str, peers: bool) -> Path:
    if fold == 'late' and not peers:
        return ART / f'{task}_0.cbm'
    return STUDY / f'{fold}_{task}_{"peers" if peers else "base"}.cbm'


def matrix(day: int, task: str, peers: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_pickle(CACHE / f'{day}.pkl')
    x = df[NAMES]
    if peers:
        x = pd.concat([x, pd.read_pickle(WORK / f'context_{day}.pkl')], axis=1)
    valid = df[task].ne(9)
    return df.loc[valid, ['run', 'ts', task]], x.loc[valid]


def fit(fold: str, task: str, peers: bool) -> None:
    path = model_path(fold, task, peers)
    if path.parent == ART:
        return
    parts = [matrix(day, task, peers) for day in FOLDS[fold]['train']]
    x = pd.concat([part[1] for part in parts], ignore_index=True)
    y = np.concatenate([part[0][task].to_numpy() for part in parts])
    del parts
    params = json.loads((ART / f'{task}_0.json').read_text())['params']
    model = CatBoostClassifier(**params)
    model.fit(x, y)
    assert list(model.classes_) == [-1, 0, 1]
    model.save_model(str(path))
    save(
        path.with_suffix('.json'),
        dict(
            fold=fold,
            task=task,
            train_n=len(y),
            params=params,
            columns=list(x),
            importance=dict(zip(x.columns, model.feature_importances_.tolist())),
        ),
    )
    print(path.name, 'ready')


def probabilities(fold: str, task: str, peers: bool) -> None:
    model = CatBoostClassifier()
    model.load_model(str(model_path(fold, task, peers)))
    for split in ('validation', 'test'):
        for day in FOLDS[fold][split]:
            frame, x = matrix(day, task, peers)
            assert list(x) == model.feature_names_
            pred = model.predict_proba(x, thread_count=THREADS)
            np.save(WORK / f'{fold}_{task}_{int(peers)}_{day}.npy', pred)


if __name__ == '__main__':
    STUDY.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    save(STUDY / 'folds.json', FOLDS)
    context(Path(sys.argv[1]))
    for fold in ('late', 'early'):
        for task in ('direction', 'turn'):
            for peers in (False, True):
                fit(fold, task, peers)
                probabilities(fold, task, peers)
