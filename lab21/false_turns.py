"""Frozen October turn diagnostics. Future closes enter only after scoring the 64-bar window."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aligned_features import oriented
from continuous_data import day_frame
from ds64 import DSModel
from labels_v1 import MIN_TURN_ATR, MINUTE_MS, RADIUS
from market_study import FOLDS
from prepare import OUT, save

Mask = NDArray[np.bool_]
Keys = NDArray[np.int64]
Summary = dict[str, Any]
STRIDE = 2**32  # Slot per symbol/sign. All October epoch minutes are far from either edge.
UNMATCHED = RADIUS + 1
REASONS = ('break', 'retest', 'held')
RESULTS = ('exact', 'early', 'late', 'duplicate', 'no_event', 'censored')


def match(key: Keys, called: Mask, event: Mask) -> tuple[Keys, Keys, Mask]:
    """Unique minute keys within signed tracks. Offset = alert time minus event time.

    Greedy by absolute offset, preferring the early alert on ties. For any one offset,
    every pair is disjoint. Both returned offset vectors use the input row order.
    """
    if len(np.unique(key)) != len(key):
        raise ValueError('Expected unique signed minute keys')
    alerts = np.flatnonzero(called)
    events = np.flatnonzero(event)
    events = events[np.argsort(key[events])]
    targets = key[events]
    a = np.full(len(key), UNMATCHED, dtype=np.int64)
    e = a.copy()
    nearby = np.zeros(len(key), dtype=bool)
    for lag in sorted(range(-RADIUS, RADIUS + 1), key=abs):
        expected = key[alerts] - lag
        indices = np.searchsorted(targets, expected)
        ok = indices < len(targets)
        ok[ok] = targets[indices[ok]] == expected[ok]
        left, right = alerts[ok], events[indices[ok]]
        nearby[left] = True
        free = (a[left] == UNMATCHED) & (e[right] == UNMATCHED)
        a[left[free]] = lag
        e[right[free]] = lag
    return a, e, nearby


def history(key: Keys, called: Mask) -> Keys:
    """Same-sign alerts strictly in [t-5, t). Diagnostic only, never a model feature."""
    alerts = np.sort(key[called])
    return np.searchsorted(alerts, key) - np.searchsorted(alerts, key - RADIUS)


def barriers(c: pd.DataFrame) -> pd.DataFrame:
    """Ex-post failures of the two right-hand conditions, in oriented close prices."""
    future = c[[f'next_{i}' for i in range(1, RADIUS + 1)]].to_numpy(dtype=float)
    move = (future - c.close.to_numpy()[:, None]) * c.side.to_numpy()[:, None]
    breached = move <= 0
    reached = move >= MIN_TURN_ATR * c.scale.to_numpy()[:, None]
    minimum = move.min(axis=1)
    return pd.DataFrame(
        {
            'wall': np.where(minimum < 0, 0, np.where(minimum == 0, 1, 2)),
            'span': reached.any(axis=1),
            'first_touch': np.where(breached.any(axis=1), breached.argmax(axis=1) + 1, 0),
            'span_first': reached.any(axis=1) & (reached.argmax(axis=1) < breached.argmax(axis=1)),
        }
    )


def collect(head: DSModel, days: list[int]) -> tuple[pd.DataFrame, Keys]:
    parts = []
    observed = []
    codes: dict[str, int] = {}
    for day in days:
        frame = day_frame(day, days)
        for symbol in frame.symbol.unique():
            codes.setdefault(symbol, len(codes))
        minute = frame.ts.to_numpy() // MINUTE_MS
        assert np.all((minute > RADIUS) & (minute < STRIDE - RADIUS))
        base = 2 * STRIDE * frame.symbol.map(codes).to_numpy(dtype='int64') + minute
        observed.append(base[frame.turn.ne(9)])
        eligible = frame.side.ne(0)
        assert (frame.turn.isin([9, 0]) | frame.turn.eq(frame.side)).all()
        c = frame.loc[eligible]
        assert c.turn.ne(9).all() and c.scale.gt(0).all()
        x = oriented(c)
        assert list(x) == head.model.feature_names_
        p = head.model.predict_proba(x, thread_count=1)[:, 1]
        # All further calculations are evaluation only.
        info = barriers(c)
        info['base'] = base[eligible]
        info['minute'] = minute[eligible]
        info['up'] = c.side.to_numpy() > 0
        info['event'] = c.turn.to_numpy() != 0
        assert np.array_equal(info.event, (info.wall == 2) & info.span)
        info['score'] = p
        for field in ('zero_volume', 'volume_ratio', 's_step', 'aligned_s_loc', 'range', 'wick'):
            info[field] = x[field].to_numpy()
        parts.append(info)
        del x, c, frame
    return pd.concat(parts, ignore_index=True), np.sort(np.concatenate(observed))


def metrics(hits: int, calls: int, events: int) -> Summary:
    return {
        'hits': hits,
        'precision': round(hits / calls, 6) if calls else None,
        'recall': round(hits / events, 6) if events else None,
        'f1': round(2 * hits / max(1, calls + events), 6),
    }


def evaluate(fold: str) -> Summary:
    head = DSModel('turn', fold=fold, aligned=True)
    days = FOLDS[fold]['test']
    cut = float(head.policy['cut'])
    rows, observed = collect(head, days)
    score, event = rows.score.to_numpy(), rows.event.to_numpy()
    called = score >= cut
    base = rows.base.to_numpy()
    key = base + STRIDE * rows.up.to_numpy(dtype=np.int64)
    # A missing neighbouring target can hide a timing match. Count such residuals separately.
    full = (
        np.searchsorted(observed, base + RADIUS, side='right') - np.searchsorted(observed, base - RADIUS)
        == 2 * RADIUS + 1
    )
    del base
    a, e, nearby = match(key, called, event)
    hit = a == 0
    early = a < 0
    late = (a > 0) & (a != UNMATCHED)
    duplicate = nearby & (a == UNMATCHED)
    absent = called & ~nearby
    misses = event & ~hit
    lost = event & (e == UNMATCHED)
    masks = (hit, early, late, duplicate, absent & full, absent & ~full)
    outcomes = {name: int(mask.sum()) for name, mask in zip(RESULTS, masks, strict=True)}
    calls, events = int(called.sum()), int(event.sum())
    assert outcomes['late'] == 0  # Strict right extremum excludes same-sign candidates for 5 minutes.
    assert sum(outcomes.values()) == calls
    assert np.array_equal(hit, event & called)
    assert events - lost.sum() == hit.sum() + early.sum() + late.sum()
    previous = history(key, called)
    false = called & ~hit
    wall, span = rows.wall.to_numpy(), rows.span.to_numpy()
    touch = rows.first_touch.to_numpy()

    def failure_modes(subset: Mask) -> Summary:
        return {
            'n': int(subset.sum()),
            'right_side': {
                reason: {
                    'reached': int((subset & (wall == i) & span).sum()),
                    'insufficient': int((subset & (wall == i) & ~span).sum()),
                }
                for i, reason in enumerate(REASONS)
            },
            'reached_before_touch': int((subset & rows.span_first.to_numpy()).sum()),
            'first_touch_minutes_1_to_5': np.bincount(touch[subset], minlength=6)[1:].tolist(),
        }

    # Compute overall alignment before slicing, so an event and its alert can straddle a bin.
    def slices(bins: Keys) -> dict[str, list[int]]:
        stats = np.column_stack(
            [
                np.bincount(bins[mask], minlength=int(bins.max()) + 1)
                for mask in (
                    np.ones(len(rows), dtype=bool),
                    event,
                    called,
                    hit,
                    early,
                    duplicate,
                    lost,
                    false & (wall == 0),
                    false & ~span,
                )
            ]
        )
        return {str(i): row.tolist() for i, row in enumerate(stats) if row[0]}

    close_minute = rows.minute.to_numpy() + 1
    sparse = np.digitize(np.rint(rows.zero_volume * 30), [1, 4])
    step = np.digitize(rows.s_step, np.array([0.1, 0.3], dtype=np.float32))
    volume_bounds = np.log1p([0.5, 2.0]).astype(np.float32)
    location = np.digitize(rows.aligned_s_loc, [-0.5, 0.5])
    location[rows.range == 0] = 3  # No meaningful in-bar location when high equals low.
    by = {
        'utc_hour_of_close': slices(close_minute // 60 % 24),
        'phase_5_of_close': slices(close_minute % 5),
        'turn_up': slices(rows.up.to_numpy(dtype='int64')),
        'previous_same_sign_calls_5_capped_at_3': slices(np.minimum(previous, 3)),
        'zero_volume_bars_30_at_1_4': slices(sparse),
        'current_volume_over_mean30_at_0.5_2': slices(np.digitize(rows.volume_ratio, volume_bounds)),
        'min_nonzero_close_step_atr_at_0.1_0.3': slices(step),
        'joint_1_step_ge_0.3_plus_2_zero_volume_bars_ge_4': slices((step == 2) + 2 * (sparse == 2)),
        'oriented_close_location_at_-0.5_0.5_3_if_zero_range': slices(location),
        'bar_range_atr_at_0.75_1.5': slices(np.digitize(rows.range, [0.75, 1.5])),
        'rejection_wick_atr_at_0.1_0.4': slices(np.digitize(rows.wick, [0.1, 0.4])),
        'score_minus_cut_at_-0.03_-0.01_0_0.01_0.03_0.1': slices(
            np.digitize(score - cut, [-0.03, -0.01, 0, 0.01, 0.03, 0.1])
        ),
    }
    reference = json.loads((OUT / 'delivery/reports/confidence.json').read_text())[fold]
    check = reference['test']['policies']['matched']
    assert head.version == reference['model_version'] and cut == check['threshold']
    assert (len(observed), events, calls, hit.sum()) == tuple(
        check[k] for k in ('n', 'events', 'calls', 'hits')
    )
    return {
        'days': days,
        'model': head.version,
        'cut': cut,
        'eligible': len(observed),
        'candidates': len(rows),
        'calls': calls,
        'events': events,
        'exact': metrics(int(hit.sum()), calls, events),
        'within_5': metrics(int((e != UNMATCHED).sum()), calls, events),
        'calls_by_outcome': outcomes,
        'calls_minus_event_minute': {str(d): int((a == d).sum()) for d in range(-RADIUS, RADIUS + 1)},
        'misses': {
            'total': int(misses.sum()),
            'rejected_by_candidate': 0,
            'below_score_cut': int((misses & ~called).sum()),
            'within_1pp_of_cut': int((misses & (score >= cut - 0.01)).sum()),
            'rescued_by_nearby': int((misses & ~lost).sum()),
            'unmatched': int(lost.sum()),
            'unmatched_incomplete_support': int((lost & ~full).sum()),
        },
        'false_calls': {
            'all': failure_modes(false),
            'early': failure_modes(early),
            'duplicate': failure_modes(duplicate),
            'no_event': failure_modes(absent & full),
        },
        'by': by,
    }


if __name__ == '__main__':
    out = OUT / 'lab21'
    out.mkdir(exist_ok=True)
    results: Summary = {
        'definition': 'Same symbol and sign, exact first, then nearest within 5 minutes, early first on ties.',
        'support': 'Censored = no match and incomplete ±5 eligible neighbourhood. Other matches use all available rows.',
        'future': 'Ex-post only. Break crosses the candidate close, retest ties without crossing, held stays strict.'
        ' Reached = 0.65 ATR on at least one of the next five closes, irrespective of sequence.',
        'slices': 'Zero-based bins, inclusive lower bounds. Outcomes indexed by alert, lost indexed by event.'
        ' Prior calls use historical model outputs only for diagnostics, outside the 64-bar API contract.',
        'slice_columns': [
            'candidates',
            'events',
            'calls',
            'exact',
            'early',
            'duplicate',
            'lost',
            'false_break',
            'false_insufficient',
        ],
    }
    for name in FOLDS:
        results[name] = evaluate(name)
        print(name, results[name]['calls_by_outcome'], results[name]['misses'], flush=True)
    save(out / 'false_turns.json', results)
