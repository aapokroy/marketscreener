"""Rebuild October research inputs from the verified ZIP and frozen model files.

Export TMPDIR=$(mktemp -d) before starting Python. Keep this environment for
subsequent lab21 commands; they resolve the same private cache via prepare.CACHE.
No model is trained and no file in experiment/ is changed by this command.
"""

from __future__ import annotations

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit_rd
import continuous_data
import prepare
from continuous_data import PAST, day_frame, midnight
from labels_v1 import DAY_MS, MINUTE_MS
from market_study import FOLDS
from prepare import CACHE, OUT
from tf_bars import DEST, SHORT, TF, WORK, aggregate
from tf_combine import combine, decision_stats, inputs, load
from tf_local import Higher, LocalDecision
from tf_models import compact
from tf_stack_data import INPUTS, partitions


def build_minutes(archive: Path) -> None:
    """Reuse the legacy checks with their generated manifests in disposable staging."""
    tmp = os.environ.get('TMPDIR')
    if not tmp or Path(tmp).resolve() != CACHE.parent.resolve():
        raise ValueError('Set TMPDIR to a fresh writable directory before starting Python')
    expected = json.loads((OUT / 'dataset-manifest.json').read_text())['sha256']
    with archive.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != expected:
            raise ValueError('Expected the original October ZIP')
    # Never enter, trust, or replace a pre-existing research cache.
    CACHE.mkdir(mode=0o700, exist_ok=False)
    continuous_data.WORK.mkdir()
    with TemporaryDirectory(dir=CACHE) as staging:
        scratch = Path(staging)
        paths = {
            'OUT': scratch,
            'ART': scratch / 'artifacts',
            'REPORTS': scratch / 'reports',
            'CACHE': scratch,
        }
        with patch.multiple(prepare, **paths):
            prepare.build(archive)
        with patch.multiple(audit_rd, OUT=scratch, DEST=scratch / 'signals64', CACHE=scratch):
            audit_rd.audit(archive)
        with patch.object(continuous_data, 'CACHE', scratch):
            for day in audit_rd.DAYS:
                summary = continuous_data.build(day)
                print('continuous', day, summary['anchors'], flush=True)


def minute_inputs(frame: pd.DataFrame, model: LocalDecision, day: int) -> pd.DataFrame:
    """The short Decision stack uses pre-policy direction and unaligned turn_0 probabilities."""
    if model.direct.name != 'direction_ols' or model.turn.name != 'turn_0':
        raise ValueError('unexpected minute heads')
    direct = model.direct.model
    turn = model.turn.model
    p = direct.predict_proba(frame[direct.feature_names_], thread_count=1)
    side = frame.side.to_numpy()
    candidate = side != 0
    q = np.zeros(len(frame))
    if candidate.any():
        q[candidate] = turn.predict_proba(frame.loc[candidate, turn.feature_names_], thread_count=1)[:, 1]
    result = frame[['symbol', 'ts', 'turn', 'side', 'direction']].copy()
    result['day'] = day
    move = frame.next_5 - frame.close
    result['decision'] = np.where(move >= frame.scale, 1, np.where(move <= -frame.scale, -1, 0)).astype(
        'int8'
    )
    result[INPUTS] = np.column_stack((p[:, 0], p[:, 2], q * (side < 0), q * (side > 0))).astype('float32')
    result['issued'] = frame.ts + MINUTE_MS
    return result


def higher_inputs(raw: pd.DataFrame, base: pd.DataFrame, head: Higher) -> pd.DataFrame:
    """Score only complete higher bins visible inside the current 64 closed minutes."""
    size, count = head.size, head.count
    step = size * MINUTE_MS
    end = base.issued // step * step
    if (end - count * step < base.ts - PAST).any():
        raise ValueError('outside 64-bar window')
    bins = aggregate(raw, size)
    bins = bins.loc[bins.complete].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(bins[['symbol', 'available']])
    lookup = index.get_indexer(pd.MultiIndex.from_arrays([base.symbol, end]))
    unique, inverse = np.unique(lookup, return_inverse=True)
    first = unique - count + 1
    symbols = bins.symbol.to_numpy()
    times = bins.available.to_numpy()
    if (
        (first < 0).any()
        or (symbols[first] != symbols[unique]).any()
        or (times[unique] - times[first] != (count - 1) * step).any()
    ):
        raise ValueError('missing or discontinuous higher bars')
    x = compact(bins, count).iloc[unique]
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('invalid higher-frame features')
    values = []
    for task in ('direction', 'turn'):
        model = head.models[task]
        if list(x) != model.feature_names_:
            raise ValueError('unexpected higher-frame schema')
        p = model.predict_proba(x, thread_count=1)
        values.extend((p[inverse, 0], p[inverse, 2]))
    tag = TF[size] + '_'
    result = pd.DataFrame(np.column_stack(values), columns=INPUTS, dtype='float32').add_prefix(tag)
    result[tag + 'available'] = end.to_numpy()
    return result


def build_short(fold: str) -> None:
    model = LocalDecision(fold)
    meta = json.loads((DEST / f'{fold}_short_combined.json').read_text())
    for split, days in partitions(fold).items():
        if meta['periods'][split] != days:
            raise ValueError('unexpected split')
        parts: dict[str, list[pd.DataFrame]] = {'base': []}
        for size in SHORT:
            parts[TF[size] + '_short'] = []
        for day in days:
            # day_frame purges both boundaries for fit and tune separately.
            frame = day_frame(day, days)
            frame = frame.loc[frame.scale.gt(0)].reset_index(drop=True)
            base = minute_inputs(frame, model, day)
            del frame
            parts['base'].append(base)
            raw = continuous_data.support(day)
            raw = raw.loc[raw.timestamp < midnight(day) + DAY_MS]
            for size, head in model.higher.items():
                parts[TF[size] + '_short'].append(higher_inputs(raw, base, head))
            del raw
        for name in list(parts):
            pd.concat(parts.pop(name), ignore_index=True).to_pickle(WORK / f'{fold}_{split}_{name}.pkl')
        data = load(fold, split, 'short')
        if (
            len(data) != meta['counts'][split]
            or not data.ts.is_monotonic_increasing
            or data.duplicated(['symbol', 'ts']).any()
            or not np.isfinite(data[inputs('multi')].to_numpy()).all()
        ):
            raise ValueError('unexpected short-stack coverage')
        if split == 'test':
            p = model.net.predict_proba(data[inputs('multi')], thread_count=1)
            pred = combine(p, model.meta['weight'])
            stats = decision_stats(data.decision.to_numpy(), pred)
            if stats['matrix'] != model.meta['matrix']:
                raise ValueError('Decision confusion matrix differs from the frozen report')
        print(fold, split, len(data), 'verified', flush=True)
        del data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    build_minutes(args.archive)
    WORK.mkdir()
    for fold in FOLDS:
        build_short(fold)
    print('Cache ready:', CACHE)


if __name__ == '__main__':
    main()
