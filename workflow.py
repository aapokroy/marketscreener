"""CPU training in a dedicated build directory. Never write into the delivered models."""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from aligned_features import oriented
from continuous_data import DEST, day_frame
from ds64 import DSModel
from fit_continuous import fit
from market_study import FOLDS
from prepare import CACHE, OUT, ROOT, save
from stack.frozen import identifier
from turn_candidate import export

Record = dict[str, Any]


def schedule() -> list[str]:
    spec = json.loads((ROOT / 'configs/walk.json').read_text())['folds']
    for name, stages in spec.items():
        train, meta, tune, test = [list(range(a, b + 1)) for a, b in stages]
        assert train[-1] < meta[0] <= meta[-1] < tune[0] <= tune[-1] < test[0]
        fold = {'train': train, 'validation': meta + tune, 'test': test}
        assert FOLDS.get(name, fold) == fold
        FOLDS[name] = fold
    return list(spec)


def exact_cut(valid: pd.DataFrame) -> float:
    """Maximise signed event F1 over complete score ties. Prefer fewer alerts on equality."""
    candidates = valid[valid.side.ne(0)]
    events = int(valid.turn.ne(0).sum())
    if not events or candidates.empty or not valid.turn.isin([-1, 0, 1]).all():
        raise ValueError('invalid turn validation set')
    scores = candidates.p_turn.to_numpy()
    hit = candidates.turn.eq(candidates.side).to_numpy()
    idx = np.argsort(-scores)
    p = scores[idx]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    f1 = 2 * hit[idx].cumsum()[ends] / (events + ends + 1)
    return float(p[ends[f1.argmax()]])


def validation_cut(name: str, turn: DSModel) -> float:
    days = FOLDS[name]['validation']
    parts = []
    for day in days:
        raw = day_frame(day, days)
        part = raw.loc[raw.turn.ne(9), ['side', 'turn']].copy()
        part['p_turn'] = 0.0
        candidates = raw.side.ne(0) & raw.turn.ne(9)
        if candidates.any():
            part.loc[part.side.ne(0), 'p_turn'] = turn.model.predict_proba(
                oriented(raw.loc[candidates]),
                thread_count=2,
            )[:, 1]
        parts.append(part)
    return exact_cut(pd.concat(parts, ignore_index=True))


def train_heads(name: str) -> None:
    if ROOT / 'tmp' not in CACHE.parents or not (ROOT / '.training').is_file():
        raise RuntimeError('Use make reproduce in a separate directory')
    for path in (DEST, OUT / 'delivery'):
        path.mkdir(exist_ok=True)
    fit(name, 'direction_ols')
    if name == 'late':
        fit(name, 'turn_0')  # reference head for service comparisons only
    save(
        DEST / f'{name}_policy.json',
        {'chosen': 'direction_ols', 'direction_ols': {'weight': 0.9}, 'turn_0': {'cut': 0.185}},
    )
    save(DEST / f'{name}_stability.json', {'name': 'direction_ols', 'weight': 0.9, 'margin': 0.03})
    parts = []
    for day in FOLDS[name]['train']:
        bars = day_frame(day, FOLDS[name]['train'])
        rows = bars.loc[bars.side.ne(0)]
        parts.append(oriented(rows).assign(target=rows.turn.abs()))
    matrix = pd.concat(parts, ignore_index=True)
    del parts, bars, rows
    target = matrix.pop('target')
    assert set(target.unique()) == {0, 1}
    head = CatBoostClassifier(
        iterations=120,
        depth=6,
        learning_rate=0.13,
        has_time=True,
        border_count=64,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    print(name, 'aligned turn', matrix.shape, flush=True)
    head.fit(matrix, target)
    del matrix
    head.save_model(str(OUT / f'delivery/{name}_candidate.cbm'))
    export(name, {'n_train': len(target), 'policies': {'aligned': {'matched': 0.185}}})
    turn = DSModel('turn', aligned=True, fold=name)
    direction = DSModel('direction', fold=name)
    spec = {'turn': turn.version, 'direction': direction.version, 'turn_cut': validation_cut(name, turn)}
    index = ROOT / 'manifests/service-model.json'
    entries = json.loads(index.read_text()) if index.exists() else {}
    entries[name] = {'version': identifier(spec), 'policy': spec}
    save(index, entries)


if __name__ == '__main__':
    folds = schedule()
    for name in sys.argv[1:] or ['late']:
        assert name in folds
        train_heads(name)
