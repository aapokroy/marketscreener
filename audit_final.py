"""Evaluate the actual 64-minute policy, retaining Direction when ATR is zero."""

from __future__ import annotations

import sys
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
from prepare import OUT, save
from score_period import metrics, predict_models, read_archive, symbol_batches
from signals64 import extra
from stack.engine import Engine, _design
from stack.frozen import policy
from workflow import schedule

Record = dict[str, Any]


def feature_parity(raw: pd.DataFrame, direction: DSModel, turn: DSModel) -> Record:
    sample = raw.groupby('symbol', sort=False).head(250).reset_index(drop=True)
    times = sample.timestamp.to_numpy()
    names = sample.symbol.to_numpy()
    ok = (times[66:] - times[:-66] == 66 * 60000) & (names[66:] == names[:-66])
    idx = np.flatnonzero(ok) + 66
    idx = np.unique(np.r_[pd.Series(idx).groupby(names[idx]).first().to_numpy(), idx[::97]])
    windows = [sample.iloc[i - 63 : i + 1] for i in idx]
    online = _design(windows, direction, turn)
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


def chunk(raw: pd.DataFrame, direction: DSModel, turn: DSModel) -> pd.DataFrame:
    b = raw.reset_index(drop=True)
    df = predict_models(b, direction, turn)
    idx = pd.MultiIndex.from_frame(b[['symbol', 'timestamp']]).get_indexer(
        pd.MultiIndex.from_frame(df[['symbol', 'ts']])
    )
    assert (idx >= 63).all()
    h, l, c = b[['high', 'low', 'close']].to_numpy(float).T
    scale = _previous_atr(h, l, c)[idx - 63]
    valid = df.ty.ne(9)
    np.testing.assert_array_equal(valid, scale > 0)
    return df


def compact(df: pd.DataFrame) -> Record:
    z = df.loc[df.ty.ne(9)]
    out = {
        'n': len(df),
        'eligible': len(z),
        'direction': scores(confusion(df.dy.to_numpy(), df.direction.to_numpy()))['macro_f1'],
    }
    if len(z):
        m = event_metrics(z.ty.to_numpy(), z.turn.to_numpy())
        out.update(
            {
                'turn_' + k: m[k]
                for k in ('event_f1', 'precision_events', 'recall_events', 'hits', 'alarms', 'events')
            }
        )
    return out


def first_signals(data: pd.DataFrame) -> Record:
    """Exact signed hits preceded by a false alert of that sign within five valid minutes."""
    z = data.loc[data.ty.ne(9)].sort_values(['symbol', 'ts'])
    t = z.ts.to_numpy()
    names = z.symbol.to_numpy()
    new = (np.diff(t) != 60000) | (names[1:] != names[:-1])
    run = np.cumsum(np.r_[True, new])
    y = z.ty.to_numpy()
    call = z.turn.to_numpy()
    hit = (call == y) & (y != 0)
    wrong = (call != 0) & (call != y)
    in_series = np.zeros(len(z), dtype=bool)
    triple = (
        (run[2:] == run[:-2])
        & (call[2:] == call[1:-1])
        & (call[1:-1] == call[:-2])
        & wrong[2:]
        & wrong[1:-1]
        & wrong[:-2]
    )
    for start in range(3):
        in_series[start : start + len(triple)] |= triple
    early = np.zeros(len(z), dtype=bool)
    for j in range(1, 6):
        early[j:] |= wrong[:-j] & (call[:-j] == y[j:]) & (run[:-j] == run[j:])
    return {
        'hits': int(hit.sum()),
        'fp_in_runs_3plus': int(in_series.sum()),
        'preceded': int((hit & early).sum()),
        'first': int((hit & ~early).sum()),
    }


def audit(archive: Path, name: str, dest: Path) -> None:
    days = FOLDS[name]['test']
    print('evaluating', name, days, flush=True)
    direction = DSModel('direction', fold=name)
    turn = DSModel('turn', fold=name, aligned=True)
    record = policy(name, turn, direction)
    spec = record['policy']
    turn.policy['cut'] = spec['turn_cut']
    raw = read_archive(archive, midnight(days[0]), midnight(days[-1]) + DAY_MS)
    parity = feature_parity(raw, direction, turn)
    data = pd.concat([chunk(g, direction, turn) for g in symbol_batches(raw, 80_000)], ignore_index=True)
    result = metrics(data)
    summary = pd.DataFrame({s: compact(g) for s, g in data.groupby('symbol')}).T
    summary.to_csv(dest / f'{name}_instruments.csv', index_label='symbol')
    report = {
        'days': days,
        'version': record['version'],
        'turn_cut': spec['turn_cut'],
        'feature_parity': parity,
        'first_signals': first_signals(data),
        'pooled': result,
        'summary': compact(data),
        'by_day': {
            str(d): compact(g) for d, g in data.groupby(pd.to_datetime(data.ts, unit='ms', utc=True).dt.day)
        },
    }
    save(dest / f'{name}.json', report)
    print(name, report['summary'], flush=True)


def production(archive: Path, dest: Path) -> None:
    from stack.turn import BUDGET

    service = Engine()
    days = FOLDS['late']['test']
    raw = read_archive(archive, midnight(days[0]), midnight(days[-1]) + DAY_MS)
    data = pd.concat(
        [predict_models(g, service.direction, service.family) for g in symbol_batches(raw, 60_000)],
        ignore_index=True,
    )
    z = data.loc[data.ty.ne(9)]
    z = z.assign(fp=z.turn.ne(0) & z.turn.ne(z.ty), hit=z.turn.ne(0) & z.turn.eq(z.ty), events=z.ty.ne(0))
    tab = z.groupby('symbol').agg(
        n=('ts', 'size'), fp=('fp', 'sum'), hits=('hit', 'sum'), events=('events', 'sum')
    )
    tab['fp_h'] = 60 * tab.fp / tab.n
    macro = float(tab.fp_h.mean())
    print('macro FP/h', macro, flush=True)
    summary = compact(data)
    base = compact(data.assign(turn=data.balance))
    report = {
        'version': service.base_version,
        'budget': BUDGET,
        'macro_fp_h': macro,
        'summary': summary,
        'balance': base,
        'pooled': metrics(data),
        'first_signals': first_signals(data),
    }
    save(dest / 'turn5.json', report)
    print(summary, base, report['first_signals'], flush=True)
    tab.to_csv(dest / 'turn5_instruments.csv')


if __name__ == '__main__':
    archive = Path(sys.argv[1])
    directory = OUT / 'validation'
    directory.mkdir(exist_ok=True)
    schedule()
    if len(sys.argv) > 2:
        for fold in sys.argv[2:]:
            audit(archive, fold, directory)
    else:
        production(archive, directory)
