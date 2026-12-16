"""CPU training in a dedicated build directory. Never write into the delivered models."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from typing import Any

import pandas as pd
from catboost import CatBoostClassifier

from aligned_features import oriented
from continuous_data import DEST, FUTURE, PAST, day_frame, midnight
from ds64 import DSModel
from fit_continuous import fit
from lab21.selective import oriented_meta
from market_study import FOLDS
from prepare import CACHE, OUT, ROOT, save
from stack.frozen import DECISION_POLICY, identifier
from tf_stack_data import partitions
from threshold_study.run import run
from threshold_study.validation import data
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
        assert partitions(name) == {'fit': meta, 'tune': tune, 'test': test}
    return list(spec)


def train_heads(name: str) -> None:
    if ROOT / 'tmp' not in CACHE.parents or not (ROOT / '.training').is_file():
        raise RuntimeError('Use make reproduce in a separate directory')
    for path in (DEST, OUT / 'delivery', OUT / 'lab21', OUT / 'threshold_study', OUT / 'final'):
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
    valid = data(name, turn, direction)
    days = partitions(name)['fit']
    mask = (valid.ts >= midnight(days[0]) + PAST) & (valid.ts + FUTURE < midnight(days[-1] + 1))
    meta = valid.loc[mask & valid.side.ne(0) & valid.turn.ne(9)]
    x = oriented_meta(meta, False)
    y = meta.joint.eq(meta.side).astype('int8')
    print(name, 'joint', x.shape, flush=True)
    model = CatBoostClassifier(
        iterations=90,
        depth=4,
        learning_rate=0.11,
        has_time=True,
        border_count=64,
        allow_writing_files=False,
        verbose=False,
        thread_count=2,
    )
    model.fit(x, y)
    path = OUT / f'lab21/{name}_select_joint.cbm'
    model.save_model(str(path))
    digest = sha256(path.read_bytes()).hexdigest()
    index = path.parent / 'selective.json'
    entries = json.loads(index.read_text()) if index.exists() else {}
    entries[name] = {
        'heads': {
            'joint': {'sha256': digest, 'count': len(y), 'positives': int(y.sum()), 'columns': list(x)}
        }
    }
    save(index, entries)
    del valid, meta, x, y
    run(name)
    folder = OUT / 'threshold_study'
    cal = json.loads((folder / f'{name}_calibration.json').read_text())
    options = pd.read_csv(folder / f'{name}_options.csv', float_precision='round_trip')
    picks = options.loc[options['bound'].eq('lower') & options.minimum.eq(0.225)]
    cuts = {method: g.set_index('side').cut.to_dict() for method, g in picks.groupby('method')}
    cuts.setdefault('joint', {})
    spec = {
        'turn': turn.version,
        'direction': direction.version,
        'turn_cut': cal['optimum']['cut'],
        'decision': DECISION_POLICY,
        'sha256': digest,
        'minimum': 0.225,
        'cuts': cuts,
    }
    index = ROOT / 'manifests/service-model.json'
    entries = json.loads(index.read_text()) if index.exists() else {}
    entries[name] = {'version': identifier(spec), 'policy': spec}
    save(index, entries)


if __name__ == '__main__':
    folds = schedule()
    for name in sys.argv[1:] or ['late']:
        assert name in folds
        train_heads(name)
