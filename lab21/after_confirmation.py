"""Paired Turn diagnostics from the target close and the first observable issue close.

Run python -m lab21.after_confirmation after lab21.confirmation and the October cache.
No fitting, threshold selection or simulated execution.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from audit_rd import WORK as RAW
from continuous_data import day_frame, midnight
from ds64 import DSModel
from lab21.confirmation import DELAYS, REPORT, score
from labels_v1 import ATR_PERIOD, DAY_MS, HISTORY
from labels_v1 import MINUTE_MS as M
from market_study import FOLDS
from prepare import save

Record = dict[str, Any]
Labels = NDArray[np.int8]
HEADS = ('aligned', 'ml1', 'ml2')
OUTPUT = REPORT.with_name('after_confirmation.json')


def context(day: int, days: list[int]) -> pd.DataFrame:
    """Use neighboring UTC days only when they belong to the same test period."""
    start = midnight(day)
    parts = []
    for d in (day - 1, day, day + 1):
        if d in days:
            raw = pd.read_pickle(RAW / f'raw_{d}.pkl')
            take = raw.timestamp.between(start - (HISTORY - 1) * M, start + DAY_MS + 6 * M)
            parts.append(raw.loc[take, ['symbol', 'timestamp', 'high', 'low', 'close']])
    return pd.concat(parts, ignore_index=True)


def outcomes(frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Return signed price outcomes relative to the predicted extremum side."""
    b = raw.sort_values(['symbol', 'timestamp'], ignore_index=True)
    s, t = b.symbol.to_numpy(), b.timestamp.to_numpy()
    keys = pd.MultiIndex.from_frame(frame[['symbol', 'ts']])
    idx = pd.MultiIndex.from_arrays([s, t]).get_indexer(keys)
    if np.any(idx < 0) or np.any(t % M) or not keys.is_unique:
        raise ValueError('invalid support keys')
    runs = np.r_[0, np.cumsum((s[1:] != s[:-1]) | (np.diff(t) != M))]
    pos = np.flatnonzero((idx >= HISTORY - 1) & (idx + 7 < len(b)))
    i = idx[pos]
    pos = pos[runs[i - HISTORY + 1] == runs[i + 7]]
    i = idx[pos]
    group = frame.iloc[pos]
    h, low, c = b[['high', 'low', 'close']].to_numpy(float).T
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(low[1:], c[:-1])
    atr = sliding_window_view(tr, ATR_PERIOD).mean(axis=1)[i - ATR_PERIOD - 1]
    if not np.all(atr > 0):
        raise ValueError('invalid prior ATR')
    np.testing.assert_array_equal(atr, group.scale)
    np.testing.assert_array_equal(c[i], group.close)
    np.testing.assert_array_equal(c[i + 5], group.next_5)
    result = pd.DataFrame(index=group.index)
    for d in range(3):
        move = group.side.to_numpy() * (c[i + d + 5] - c[i + d])
        result[f'd{d}'] = np.where(move >= atr, 1, np.where(move <= -atr, -1, 0)).astype('int8')
    return result


def distribution(values: Labels) -> Record:
    opposite, neutral, same = np.bincount(values + 1, minlength=3).tolist()
    n = len(values)
    return {
        'n': n,
        'same': same,
        'neutral': neutral,
        'opposite': opposite,
        'same_rate': same / n if n else None,
        'neutral_rate': neutral / n if n else None,
        'opposite_rate': opposite / n if n else None,
        'accuracy_given_move': same / (same + opposite) if same + opposite else None,
    }


def summarize(alarms: pd.DataFrame, d: int) -> Record:
    result = {}
    for key, group in (
        ('all_alerts', alarms),
        ('true_turn_alerts', alarms.loc[alarms.truth]),
        ('false_turn_alerts', alarms.loc[~alarms.truth]),
    ):
        result[key] = {
            'from_t': distribution(group.d0.to_numpy()),
            'from_issue': distribution(group[f'd{d}'].to_numpy()),
        }
    return result


def evaluate(fold: str) -> Record:
    ref = json.loads(REPORT.read_text())['folds'][fold]
    models = [DSModel('turn', fold=fold, aligned=d == 0, delay=d) for d in range(3)]
    if [m.version for m in models] != ref['models'] or ref['days'] != FOLDS[fold]:
        raise ValueError('unexpected models or split')
    days = ref['days']['test']
    policies = ref['curves']['0.5']
    pieces = []
    n_full, n_pair = 0, 0
    for day in days:
        frame = day_frame(day, days)
        valid = frame.loc[frame.turn.ne(9) & (frame.scale > 0)]
        n_full += len(valid)
        outcomes_day = outcomes(valid, context(day, days))
        n_pair += len(outcomes_day)
        candidates = valid.loc[valid.side.ne(0)]
        truth = candidates.turn.eq(candidates.side)
        if int(truth.sum()) != int(valid.turn.ne(0).sum()):
            raise ValueError('event outside signed gate')
        # Keep t+3..t+7 strictly outside the inference path. Mask to common support afterwards.
        x = candidates.drop(columns=['turn', 'direction', 'next_3', 'next_4', 'next_5'])
        scored = score(x, models)[list(HEADS)].assign(truth=truth)
        pieces.append(scored.join(outcomes_day))
        del frame, valid, outcomes_day, candidates, x, scored
    full = pd.concat(pieces, ignore_index=True)
    if (n_full, len(full), int(full.truth.sum())) != tuple(
        ref['test'][k] for k in ('n', 'candidates', 'events')
    ):
        raise ValueError('reference population changed')
    paired = full.loc[full.d0.notna()].astype({f'd{d}': 'int8' for d in range(3)})
    events = int(paired.truth.sum())
    if (paired.truth & (paired.d0 < 0)).any():
        raise ValueError('signed turn cannot be opposite at t+5')
    results = {}
    for name in HEADS:
        d = DELAYS[name]
        ref_head = policies[name]
        cut = ref_head['cut']
        issued = full[name] >= cut
        if (int(issued.sum()), int((issued & full.truth).sum())) != (
            ref_head['test']['alerts'],
            ref_head['test']['tp'],
        ):
            raise ValueError('frozen policy replay mismatch')
        alerts = paired.loc[paired[name] >= cut]
        tp = int(alerts.truth.sum())
        results[name] = {
            'delay': d,
            'cut': cut,
            'alerts': len(alerts),
            'coverage': len(alerts) / n_pair,
            'turn_hits': tp,
            'turn_precision': tp / len(alerts),
            'turn_recall': tp / events,
            **summarize(alerts, d),
        }
    return {
        'test_days': days,
        'original_n': n_full,
        'n': n_pair,
        'excluded': n_full - n_pair,
        'events': events,
        'heads': results,
    }


def main() -> None:
    result = {
        'protocol': {
            'sample': 'Previously studied October 2026 UTC. Common consecutive support t-63..t+7.',
            'policy': 'Frozen target recall 0.5 cuts from confirmation.json, separately for each fold and head.',
            'timing': 'Score uses 64 closes through t+d. First nominal issue after the close of t+d.',
            'turn': 'Hit requires exact minute t and sign. Truth uses five future closes through t+5.',
            'outcomes': 'from_t uses close[t+5]-close[t]. from_issue uses close[t+d+5]-close[t+d].',
            'threshold': 'One common ATR from TR(t-30)..TR(t-1) inclusive, positive and in price units.',
            'rates': 'same and opposite require at least one ATR. Smaller changes count as neutral.',
            'accuracy_given_move': 'same / (same + opposite). All other rates include neutral outcomes.',
            'conditioning': 'Each head issues its own alerts. True and false subsets are retrospective.',
        },
        'folds': {fold: evaluate(fold) for fold in ('early', 'late')},
    }
    save(OUTPUT, result)


if __name__ == '__main__':
    main()
