"""Evaluate the actual 64-minute policy, retaining Direction when ATR is zero."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aligned_features import oriented
from continuous_data import midnight, past_moments
from ds64 import DSModel
from evaluate import confusion, scores
from features import features
from followup import event_metrics
from labels_v1 import DAY_MS, _previous_atr
from market_study import FOLDS
from mock_receiver import MockReceiver
from prepare import OUT, ROOT, save
from score_period import metrics, predict_chunk, read_archive
from signals64 import extra
from stack.engine import _design
from stack.frozen import policy
from threshold_study.validation import decision_scores
from workflow import schedule

Record = dict[str, Any]


def feature_parity(raw: pd.DataFrame, model: MockReceiver) -> Record:
    sample = raw.groupby('symbol', sort=False).head(250).reset_index(drop=True)
    times = sample.timestamp.to_numpy()
    names = sample.symbol.to_numpy()
    ok = (times[66:] - times[:-66] == 66 * 60000) & (names[66:] == names[:-66])
    idx = np.flatnonzero(ok) + 66
    idx = np.unique(np.r_[pd.Series(idx).groupby(names[idx]).first().to_numpy(), idx[::97]])
    windows = [sample.iloc[i - 63 : i + 1] for i in idx]
    online = _design(windows, model.direction, model.turn)
    state = pd.concat([features(sample).astype('float32'), past_moments(sample)], axis=1)
    event = pd.concat([state.iloc[idx], extra(sample, use_rd=False).iloc[idx]], axis=1)
    event['ts'] = times[idx]
    expected = oriented(event)
    compare = state.iloc[(idx[:, None] + np.arange(-3, 1)).ravel()]
    for a, b in ((compare, online.state), (expected, online.event)):
        assert list(a) == list(b)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    return {
        'windows': len(idx),
        'symbols': len(set(names[idx])),
        'direction_rows': 4 * len(idx),
        'turn_rows': len(idx),
        'max_abs_error': 0,
    }


def chunk(raw: pd.DataFrame, model: MockReceiver, spec: Record, name: str) -> pd.DataFrame:
    b = raw.reset_index(drop=True)
    df = predict_chunk(b, model)
    idx = pd.MultiIndex.from_frame(b[['symbol', 'timestamp']]).get_indexer(
        pd.MultiIndex.from_frame(df[['symbol', 'ts']])
    )
    assert (idx >= 63).all()
    h, l, c = b[['high', 'low', 'close']].to_numpy(float).T
    scale = _previous_atr(h, l, c)[idx - 63]
    valid = df.ty.ne(9)
    np.testing.assert_array_equal(valid, scale > 0)
    df['target'] = np.where(valid, np.where((c[idx + 5] - c[idx]) * df.ty >= scale, df.ty, 0), 9)
    active = df[valid & df.turn.ne(0)].rename(
        columns={'prob': 'p_turn', 'candidate': 'side', 'up': 'direction2', 'down': 'direction0'}
    )
    if active.empty:
        for key in ['joint', 'counter', 'product', 'turn_only']:
            df[key] = 0
        return df
    for key, prob in decision_scores(name, active).items():
        cuts = spec['cuts'].get(key, {})
        limit = active.side.map({1: cuts.get('BUY', np.inf), -1: cuts.get('SELL', np.inf)})
        df[key] = 0
        df.loc[active.index, key] = np.where(prob >= limit, active.side, 0)
    return df


def compact(df: pd.DataFrame) -> Record:
    z = df.loc[df.ty.ne(9)]
    out = {
        'n': len(df),
        'eligible': len(z),
        'direction': scores(confusion(df.dy.to_numpy(), df.direction.to_numpy()))['macro_f1'],
    }
    if len(z):
        for task, key in [('ty', 'turn'), ('target', 'joint')]:
            m = event_metrics(z[task].to_numpy(), z[key].to_numpy())
            out.update(
                {
                    key + '_' + k: m[k]
                    for k in ('event_f1', 'precision_events', 'recall_events', 'hits', 'alarms', 'events')
                }
            )
    return out


def audit(archive: Path, name: str, dest: Path) -> None:
    days = FOLDS[name]['test']
    print('evaluating', name, days, flush=True)
    with closing(MockReceiver()) as model:
        model.turn = DSModel('turn', fold=name, aligned=True)
        model.direction = DSModel('direction', fold=name)
        record = policy(name, model.turn, model.direction)
        spec = record['policy']
        model.turn.policy['cut'] = spec['turn_cut']
        raw = read_archive(archive, midnight(days[0]), midnight(days[-1]) + DAY_MS)
        parity = feature_parity(raw, model)
        groups = raw.groupby('symbol').size().cumsum() // 80000
        data = pd.concat(
            [chunk(g, model, spec, name) for _, g in raw.groupby(raw.symbol.map(groups))], ignore_index=True
        )
    z = data.loc[data.ty.ne(9)]
    result = metrics(data)
    result['decision'] = {
        k: event_metrics(z.target.to_numpy(), z[k].to_numpy())
        for k in ('joint', 'counter', 'product', 'turn_only')
    }
    summary = pd.DataFrame({s: compact(g) for s, g in data.groupby('symbol')}).T
    summary.to_csv(dest / f'{name}_instruments.csv', index_label='symbol')
    report = {
        'days': days,
        'version': record['version'],
        'turn_cut': spec['turn_cut'],
        'cuts': spec['cuts'],
        'feature_parity': parity,
        'pooled': result,
        'summary': compact(data),
        'by_day': {
            str(d): compact(g) for d, g in data.groupby(pd.to_datetime(data.ts, unit='ms', utc=True).dt.day)
        },
    }
    save(dest / f'{name}.json', report)
    print(name, report['summary'], flush=True)


if __name__ == '__main__':
    archive = Path(sys.argv[1])
    with archive.open('rb') as source:
        if (
            file_digest(source, 'sha256').hexdigest()
            != json.loads((ROOT / 'manifests/dataset-manifest.json').read_text())['sha256']
        ):
            raise ValueError('wrong archive')
    directory = OUT / 'validation'
    directory.mkdir(exist_ok=True)
    schedule()
    for fold in sys.argv[2:] or ['early', 'late']:
        audit(archive, fold, directory)
